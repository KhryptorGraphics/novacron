#!/usr/bin/python3
"""Build private v2-only torrents for p2pnet image distribution."""

import argparse
import os
from pathlib import Path

MIB = 1024 * 1024
GIB = 1024 * MIB

# swarm.sh publishes every torrent here; nothing else is written by this tool.
TORRENTS_ROOT = Path("/var/lib/p2pnet/public/torrents")


def piece_size_for(size_bytes):
    if size_bytes < 0:
        raise ValueError("size must be non-negative")
    if size_bytes <= 64 * GIB:
        return 16 * MIB
    if size_bytes <= 256 * GIB:
        return 32 * MIB
    return 64 * MIB


def checked_paths(file, out, name):
    """Resolve the image and torrent paths and confine them.

    The torrent must be TORRENTS_ROOT/<name>.torrent. The image must be a
    regular file whose base name is the published name, because libtorrent
    hashes <image directory>/<name>. Raises ValueError otherwise."""
    if not name or "/" in name or name in (".", ".."):
        raise ValueError("name must be a single filename")
    image = Path(file).resolve()
    if not image.is_file():
        raise ValueError(f"not a regular file: {image}")
    if image.name != name:
        raise ValueError(f"image file name {image.name!r} differs from the published name {name!r}")
    root = TORRENTS_ROOT.resolve()
    torrent = Path(out).resolve()
    if torrent.parent != root or torrent.name != name + ".torrent":
        raise ValueError(f"torrent must be {root / (name + '.torrent')}, not {torrent}")
    return image, torrent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("out")
    parser.add_argument("name")
    args = parser.parse_args(argv)
    try:
        image, torrent = checked_paths(args.file, args.out, args.name)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        import libtorrent as lt
    except ImportError as exc:
        parser.error(f"python3-libtorrent is required: {exc}")

    torrent.parent.mkdir(parents=True, exist_ok=True)
    fs = lt.file_storage()
    lt.add_files(fs, str(image))
    builder = lt.create_torrent(fs, piece_size_for(image.stat().st_size),
                                flags=lt.create_torrent.v2_only)
    builder.set_priv(True)
    builder.set_creator("p2pnet")
    builder.set_comment(args.name)
    lt.set_piece_hashes(builder, str(image.parent))
    temporary = torrent.with_name(torrent.name + ".tmp")
    temporary.write_bytes(lt.bencode(builder.generate()))
    os.replace(temporary, torrent)


if __name__ == "__main__":
    main()
