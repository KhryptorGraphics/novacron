#!/usr/bin/env python3
"""NovaCron api-server load, soak, WebSocket and resilience drills.

Standard library only; drives vegeta (https://github.com/tsenart/vegeta) for
HTTP load and samples the server while it runs:

  * CPU (utime+stime from /proc/<pid>/stat) and RSS (/proc/<pid>/status),
  * go_goroutines, go_sql_open/in_use_connections, go_sql_wait_count_total
    from the server's NOVACRON_METRICS_ADDR listener,
  * client backends in pg_stat_activity.

Subcommands (see scripts/perf/README.md for the full recipe):

  tokens                 log in the perf users, write $PERF_DIR/tokens.json
  load [--rates ...] [--endpoints ...] [--duration 60] [--tag run1]
  soak [--minutes 15] [--rate 100]
  ws [--count 500] [--path /api/ws/alerts]
  pg-restart [--rate 100]
  sigterm [--rate 100]
  report --tag run1      print the markdown table for one load run

Results are appended as JSON lines to $PERF_DIR/results.jsonl.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import random
import re
import shlex
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

PERF_DIR = Path(os.environ.get("PERF_DIR", "/tmp/nc-pr-perf"))
API = os.environ.get("PERF_API", "http://127.0.0.1:18196")
METRICS = os.environ.get("PERF_METRICS", "http://127.0.0.1:18197/metrics")
DB_URL = os.environ.get("DB_URL", "postgres://postgres:postgres@127.0.0.1:15446/postgres?sslmode=disable")
PG_CONTAINER = os.environ.get("PERF_PG_CONTAINER", "nc-pr-perf-pg")
VEGETA = os.environ.get("VEGETA", str(PERF_DIR / "bin" / "vegeta"))
HEAVY = os.environ.get("PERF_HEAVY", str(Path.home() / ".cache/novacron-pr/heavy"))
HERE = Path(__file__).resolve().parent
PASSWORD = "Password123!"  # dev/perf seed password (database/seeds, scripts/perf/seed.sql)
CLK_TCK = os.sysconf("SC_CLK_TCK")
RESULTS = PERF_DIR / "results.jsonl"
csv.field_size_limit(sys.maxsize)  # vegeta's CSV carries whole response bodies

ENDPOINTS = [
    "login", "health", "vms", "vms_admin", "cluster_nodes", "billing_usage",
    "billing_invoices", "marketplace_offers", "monitoring_alerts", "create_offer",
]
DEFAULT_RATES = [50, 200, 500]


# ----------------------------------------------------------------- helpers

def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def http_json(method: str, url: str, body=None, headers=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read() or b"null")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw.decode(errors="replace")


def server_pid() -> int:
    out = subprocess.run([str(HERE / "server.sh"), "pid"], capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit("api-server is not running (scripts/perf/server.sh start)")
    return int(out.stdout.strip())


def proc_cpu_seconds(pid: int) -> float | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / CLK_TCK
    except (OSError, IndexError, ValueError):
        return None


def proc_rss_mb(pid: int) -> float | None:
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


METRIC_RE = re.compile(r'^(go_goroutines|go_sql_open_connections|go_sql_in_use_connections|go_sql_wait_count_total|go_sql_wait_duration_seconds_total|novacron_http_requests_in_flight|novacron_websocket[a-z_]*)(\{[^}]*\})? ([0-9.eE+-]+)$')


def scrape_metrics() -> dict:
    out: dict = {}
    try:
        with urllib.request.urlopen(METRICS, timeout=3) as resp:
            for line in resp.read().decode().splitlines():
                m = METRIC_RE.match(line)
                if m:
                    out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    except (OSError, urllib.error.URLError):
        pass
    return out


def pg_client_backends() -> int | None:
    try:
        out = subprocess.run(
            ["psql", DB_URL, "-XtAc",
             "SELECT count(*) FROM pg_stat_activity WHERE backend_type='client backend' AND application_name <> 'psql'"],
            capture_output=True, text=True, timeout=5)
        return int(out.stdout.strip()) if out.returncode == 0 else None
    except (subprocess.SubprocessError, ValueError):
        return None


class Sampler(threading.Thread):
    """Samples the server once per `interval` seconds until stopped."""

    def __init__(self, pid: int, interval: float = 1.0, with_pg: bool = True):
        super().__init__(daemon=True)
        self.pid, self.interval, self.with_pg = pid, interval, with_pg
        self.samples: list[dict] = []
        self._stop = threading.Event()

    def run(self) -> None:
        last_cpu, last_t = proc_cpu_seconds(self.pid), time.monotonic()
        while not self._stop.wait(self.interval):
            cpu, now = proc_cpu_seconds(self.pid), time.monotonic()
            s = {"t": time.time(), "rss_mb": proc_rss_mb(self.pid)}
            if cpu is not None and last_cpu is not None:
                s["cpu_pct"] = 100 * (cpu - last_cpu) / (now - last_t)
            last_cpu, last_t = cpu, now
            s.update(scrape_metrics())
            if self.with_pg:
                s["pg_backends"] = pg_client_backends()
            self.samples.append(s)

    def stop(self) -> list[dict]:
        self._stop.set()
        self.join()
        return self.samples


def summarize(samples: list[dict]) -> dict:
    def col(k):
        return [s[k] for s in samples if s.get(k) is not None]
    out = {}
    for k in ("cpu_pct", "rss_mb", "go_goroutines", "go_sql_in_use_connections",
              "go_sql_open_connections", "pg_backends", "novacron_http_requests_in_flight"):
        v = col(k)
        if v:
            out[k] = {"avg": round(statistics.fmean(v), 1), "max": round(max(v), 1)}
    waits = col("go_sql_wait_count_total")
    if len(waits) >= 2:
        out["pool_waits"] = int(waits[-1] - waits[0])
    wdur = col("go_sql_wait_duration_seconds_total")
    if len(wdur) >= 2:
        out["pool_wait_s"] = round(wdur[-1] - wdur[0], 2)
    return out


def append_result(rec: dict) -> None:
    PERF_DIR.mkdir(parents=True, exist_ok=True)
    with RESULTS.open("a") as f:
        f.write(json.dumps(rec) + "\n")


# ------------------------------------------------------------------ tokens

def xff(n: int) -> str:
    """A distinct client address per simulated client (10.0.0.0/8)."""
    n %= 1 << 24
    return f"10.{n >> 16 & 255}.{n >> 8 & 255}.{n & 255}"


def user_email(g: int) -> str:
    return f"perf-user-{g:03d}@perf.novacron.test"


def login(email: str, client: int) -> str:
    st, body = http_json("POST", API + "/api/auth/login",
                         {"email": email, "password": PASSWORD},
                         {"X-Forwarded-For": xff(client)})
    if st != 200 or not isinstance(body, dict) or not body.get("token"):
        raise RuntimeError(f"login {email}: HTTP {st} {str(body)[:200]}")
    return body["token"]


def cmd_tokens(_args) -> dict:
    base = random.randrange(1 << 20, 1 << 23)
    tokens = {"operator": {}, "admin": {}}
    for g in list(range(1, 201)) + list(range(281, 301)):
        role = "operator" if g <= 200 else "admin"
        tokens[role][str(g)] = login(user_email(g), base + g)
    path = PERF_DIR / "tokens.json"
    path.write_text(json.dumps(tokens))
    path.chmod(0o600)
    log(f"tokens: {len(tokens['operator'])} operator, {len(tokens['admin'])} admin -> {path}")
    return tokens


def load_tokens() -> dict:
    path = PERF_DIR / "tokens.json"
    if not path.exists():
        return cmd_tokens(None)
    return json.loads(path.read_text())


# ----------------------------------------------------------------- targets

def target(method: str, path: str, token: str | None = None, body=None, extra=None) -> str:
    t = {"method": method, "url": API + path, "header": {}}
    if token:
        t["header"]["Authorization"] = ["Bearer " + token]
    if body is not None:
        t["body"] = base64.b64encode(json.dumps(body).encode()).decode()
        t["header"]["Content-Type"] = ["application/json"]
    for k, v in (extra or {}).items():
        t["header"][k] = [v]
    return json.dumps(t)


def org_of_user(g: int) -> int:
    return 1 + (g - 1) % 20


def build_targets(endpoint: str, n: int, tokens: dict, run_id: str) -> list[str]:
    ops = sorted(tokens["operator"].items(), key=lambda kv: int(kv[0]))
    admins = list(tokens["admin"].values())
    out = []
    for i in range(n):
        g, tok = ops[i % len(ops)]
        if endpoint == "login":
            # Viewers 201..280 only: a login creates a session and the oldest
            # sessions beyond AUTH_MAX_SESSIONS_PER_USER are revoked, so the
            # token pool (operators, admins) must never log in here.
            u = 201 + i % 80
            out.append(target("POST", "/api/auth/login", None,
                              {"email": user_email(u), "password": PASSWORD},
                              {"X-Forwarded-For": xff(hash((run_id, i)) & 0xFFFFFF)}))
        elif endpoint == "health":
            out.append(target("GET", "/health"))
        elif endpoint == "vms":
            out.append(target("GET", "/api/vms", tok))
        elif endpoint == "vms_admin":
            out.append(target("GET", "/api/vms", admins[i % len(admins)]))
        elif endpoint == "cluster_nodes":
            out.append(target("GET", "/api/cluster/nodes", tok))
        elif endpoint == "billing_usage":
            out.append(target("GET", "/api/billing/usage", tok))
        elif endpoint == "billing_invoices":
            out.append(target("GET", "/api/billing/invoices", tok))
        elif endpoint == "marketplace_offers":
            out.append(target("GET", "/api/marketplace/offers", tok))
        elif endpoint == "monitoring_alerts":
            out.append(target("GET", "/api/monitoring/alerts", tok))
        elif endpoint == "create_offer":
            # Operators of organizations 1..10 (registered marketplace
            # operators); node perf-mp-node-<org> is assigned to that org.
            sellers = [(gg, t) for gg, t in ops if org_of_user(int(gg)) <= 10]
            gg, t = sellers[i % len(sellers)]
            o = org_of_user(int(gg))
            out.append(target("POST", "/api/marketplace/offers", t, {
                "node_id": f"perf-mp-node-{o:02d}",
                "title": f"load offer {run_id} {i}",
                "description": "created by scripts/perf/perfdrill.py",
                "tags": ["perf", "load"],
                "usd_per_vcpu_hour": 0.02, "usd_per_gb_egress": 0.05, "usd_per_migration": 0.1,
                "max_vcpus": 4, "max_memory_mb": 4096, "max_disk_gb": 40,
            }))
        else:
            raise SystemExit(f"unknown endpoint {endpoint}")
    return out


# ------------------------------------------------------------------ vegeta

def run_vegeta(targets: list[str], rate: int, duration: float, name: str,
               pid: int, on_start=None, timeout="30s", gate=True) -> dict:
    """Runs one attack under the heavy gate while sampling; returns the report.

    vegeta's own result file keeps every response body (gigabytes for the
    large list endpoints), so the attack is piped through `vegeta encode` and
    only a compact row per request is kept in runs/<name>.res: start (ns),
    status code, latency (ns), path, transport error, and the first 200 bytes
    of non-2xx bodies.
    """
    work = PERF_DIR / "runs"
    work.mkdir(parents=True, exist_ok=True)
    tfile, rfile = work / f"{name}.targets", work / f"{name}.res"
    tfile.write_text("\n".join(targets) + "\n")
    q = shlex.quote
    script = (f"echo PERF_STARTED >&2; {q(VEGETA)} attack -format=json -targets={q(str(tfile))} "
              f"-rate={rate}/1s -duration={duration}s -timeout={timeout} -max-workers=4000 -max-body=200 "
              f"-name={q(name)} | {q(VEGETA)} encode --to csv")
    cmd = ["sh", "-c", script]
    if gate and Path(HEAVY).exists():
        cmd = [HEAVY, *cmd]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    errlines = []
    for line in p.stderr:  # blocks until the heavy gate admits the attack
        if "PERF_STARTED" in line:
            break
        errlines.append(line)
    load_start = os.getloadavg()[0]
    sampler = Sampler(pid)
    sampler.start()
    t0 = time.time()
    if on_start:
        threading.Thread(target=on_start, args=(t0,), daemon=True).start()
    stderr_tail: list[str] = []
    threading.Thread(target=lambda: stderr_tail.extend(p.stderr), daemon=True).start()
    lats, codes, errors = [], {}, {}
    first, last = None, 0
    with rfile.open("w", newline="") as out:
        w = csv.writer(out)
        for r in csv.reader(p.stdout):
            ts, code, lat, err = int(r[0]), int(r[1]), int(r[2]), r[5]
            path = "/" + r[10].split("/", 3)[3] if r[10].count("/") >= 3 else r[10]
            body = ""
            if not 200 <= code < 300 and r[6]:
                body = base64.b64decode(r[6])[:200].decode(errors="replace")
            w.writerow([ts, code, lat, path, err, body])
            lats.append(lat)
            codes[str(code)] = codes.get(str(code), 0) + 1
            if err:
                key = re.sub(r"\d+\.\d+\.\d+\.\d+:\d+", "", err)[-100:]
                errors[key] = errors.get(key, 0) + 1
            first = ts if first is None else min(first, ts)
            last = max(last, ts + lat)
    rc = p.wait()
    samples = sampler.stop()
    if rc != 0:
        raise RuntimeError(f"vegeta failed rc={rc}: {''.join(errlines)}{''.join(stderr_tail)}")
    lats.sort()
    n = len(lats)

    def pct(q):
        return round(lats[min(n - 1, max(0, int(round(q * n + 0.5)) - 1))] / 1e6, 2) if n else None

    ok = sum(v for k, v in codes.items() if k.startswith("2"))
    span = (last - first) / 1e9 if n else 0
    rec = {
        "name": name, "rate": rate, "duration_s": duration, "started": t0,
        "requests": n, "throughput": round(ok / span, 1) if span else 0,
        "p50_ms": pct(0.50), "p95_ms": pct(0.95), "p99_ms": pct(0.99),
        "max_ms": round(lats[-1] / 1e6, 1) if n else None,
        "status_codes": codes, "non2xx_pct": round(100 * (1 - ok / max(n, 1)), 2),
        "errors": dict(sorted(errors.items(), key=lambda kv: -kv[1])[:8]),
        "loadavg_start": round(load_start, 1),
        "loadavg_end": round(os.getloadavg()[0], 1), "server": summarize(samples),
        "server_first_min": summarize(samples[:60]), "server_last_min": summarize(samples[-60:]),
        "res": str(rfile),
    }
    tfile.unlink(missing_ok=True)
    return rec


def read_res(rfile: str):
    """Rows of a compact result file: (start_ns, code, latency_ns, path, error, body)."""
    with open(rfile, newline="") as f:
        for r in csv.reader(f):
            yield int(r[0]), int(r[1]), int(r[2]), r[3], r[4], r[5]


def timeline(rfile: str) -> list[dict]:
    """Per-second (relative) counts of ok / non-2xx / transport errors."""
    rows = list(read_res(rfile))
    if not rows:
        return []
    t0 = min(r[0] for r in rows)
    buckets: dict[int, dict] = {}
    for ts, code, lat, _path, _err, _body in rows:
        sec = (ts - t0) // 1_000_000_000
        b = buckets.setdefault(sec, {"s": sec, "ok": 0, "http_err": 0, "net_err": 0, "max_ms": 0.0})
        if code == 0:
            b["net_err"] += 1
        elif 200 <= code < 300:
            b["ok"] += 1
        else:
            b["http_err"] += 1
        b["max_ms"] = max(b["max_ms"], round(lat / 1e6, 1))
    return [buckets[k] for k in sorted(buckets)]


def error_kinds(rfile: str) -> dict:
    """Counts of failures by status (or transport error), path and body."""
    kinds: dict[str, int] = {}
    for _ts, code, _lat, path, err, body in read_res(rfile):
        if 200 <= code < 300:
            continue
        what = body.strip()[:80] if code else re.sub(r"\d+\.\d+\.\d+\.\d+:\d+", "", err)[-80:]
        key = f"{code} {path} {what}"
        kinds[key] = kinds.get(key, 0) + 1
    return dict(sorted(kinds.items(), key=lambda kv: -kv[1])[:12])


# ---------------------------------------------------------------- commands

def cmd_load(args) -> None:
    tokens = load_tokens() if not args.fresh_tokens else cmd_tokens(None)
    pid = server_pid()
    for ep in args.endpoints:
        for rate in args.rates:
            name = f"{args.tag}-{ep}-{rate}"
            n = max(int(rate * args.duration), 1)
            rec = run_vegeta(build_targets(ep, n, tokens, name), rate, args.duration, name, pid)
            rec.update({"kind": "load", "tag": args.tag, "endpoint": ep})
            if rec["non2xx_pct"] > 0:
                rec["error_kinds"] = error_kinds(rec["res"])
            append_result(rec)
            s = rec["server"]
            log(f"{name}: p50={rec['p50_ms']} p95={rec['p95_ms']} p99={rec['p99_ms']} ms "
                f"err={rec['non2xx_pct']}% thr={rec['throughput']} cpu={s.get('cpu_pct')} "
                f"rss={s.get('rss_mb')} inuse={s.get('go_sql_in_use_connections')} "
                f"waits={s.get('pool_waits')} codes={rec['status_codes']}")
            if not rec["status_codes"]:
                log(f"{name}: no responses: {rec['errors']}")
            time.sleep(args.pause)


def mixed_targets(tokens: dict, n: int, run_id: str) -> list[str]:
    """Read-heavy mix: health 10, vms 20, cluster 10, usage 10, invoices 10,
    offers 20, alerts 15, login 2, create_offer 3 (per 100)."""
    weights = {"health": 10, "vms": 20, "cluster_nodes": 10, "billing_usage": 10,
               "billing_invoices": 10, "marketplace_offers": 20, "monitoring_alerts": 15,
               "login": 2, "create_offer": 3}
    pools = {ep: build_targets(ep, max(n * w // 100, 1), tokens, run_id) for ep, w in weights.items()}
    out = []
    for ep, pool in pools.items():
        out.extend(pool)
    random.Random(run_id).shuffle(out)
    return out


def cmd_soak(args) -> None:
    tokens = load_tokens()
    pid = server_pid()
    name = f"soak-{int(time.time())}"
    dur = args.minutes * 60
    before = scrape_metrics() | {"rss_mb": proc_rss_mb(pid), "pg_backends": pg_client_backends()}
    rec = run_vegeta(mixed_targets(tokens, int(args.rate * dur), name), args.rate, dur, name, pid)
    time.sleep(args.settle)
    after = scrape_metrics() | {"rss_mb": proc_rss_mb(pid), "pg_backends": pg_client_backends()}
    rec.update({"kind": "soak", "idle_before": before, "idle_after": after})
    tl = timeline(rec["res"])
    rec["per_minute"] = [
        {"min": m, "ok": sum(b["ok"] for b in tl[m * 60:(m + 1) * 60]),
         "err": sum(b["http_err"] + b["net_err"] for b in tl[m * 60:(m + 1) * 60])}
        for m in range((len(tl) + 59) // 60)]
    if rec["non2xx_pct"] > 0:
        rec["error_kinds"] = error_kinds(rec["res"])
    append_result(rec)
    log(json.dumps({k: rec[k] for k in ("p50_ms", "p95_ms", "p99_ms", "non2xx_pct", "requests",
                                        "status_codes", "server_first_min", "server_last_min",
                                        "idle_before", "idle_after")}))


def ws_handshake(path: str, token: str, origin: str) -> socket.socket:
    host, port = API.split("://", 1)[1].split(":")
    s = socket.create_connection((host, int(port)), timeout=10)
    key = base64.b64encode(os.urandom(16)).decode()
    req = (f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
           f"Origin: {origin}\r\nAuthorization: Bearer {token}\r\n\r\n")
    s.sendall(req.encode())
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = s.recv(4096)
        if not chunk:
            break
        head += chunk
    status = head.split(b"\r\n", 1)[0].decode(errors="replace")
    if " 101 " not in status + " ":
        s.close()
        raise RuntimeError(f"handshake {path}: {status}")
    return s


def ws_close(s: socket.socket) -> None:
    # Masked close frame (client frames must be masked), then shut down.
    mask = os.urandom(4)
    payload = (1000).to_bytes(2, "big")
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    try:
        s.sendall(bytes([0x88, 0x80 | len(payload)]) + mask + masked)
        s.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    s.close()


def cmd_ws(args) -> None:
    tokens = load_tokens()
    toks = list(tokens["operator"].values())
    pid = server_pid()
    origin = args.origin
    time.sleep(2)
    base = scrape_metrics() | {"rss_mb": proc_rss_mb(pid)}
    socks, failures = [], []
    t0 = time.time()
    lock = threading.Lock()

    def opener(idx_range):
        for i in idx_range:
            try:
                s = ws_handshake(args.path, toks[i % len(toks)], origin)
                with lock:
                    socks.append(s)
            except Exception as e:  # noqa: BLE001 - record and continue
                with lock:
                    failures.append(str(e)[:120])

    threads = [threading.Thread(target=opener, args=(range(k, args.count, 20),)) for k in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    open_s = time.time() - t0
    time.sleep(args.hold)
    held = scrape_metrics() | {"rss_mb": proc_rss_mb(pid)}
    for s in socks:
        ws_close(s)
    samples = []
    for _ in range(args.settle):
        time.sleep(1)
        samples.append(scrape_metrics().get("go_goroutines"))
    after = scrape_metrics() | {"rss_mb": proc_rss_mb(pid)}
    rec = {"kind": "ws", "path": args.path, "count": args.count, "opened": len(socks),
           "failures": failures[:5], "failure_count": len(failures), "open_seconds": round(open_s, 2),
           "baseline": base, "held": held, "after": after, "goroutines_settle": samples}
    append_result(rec)
    log(json.dumps({k: rec[k] for k in ("path", "opened", "failure_count", "open_seconds")}))
    for label, m in (("baseline", base), ("held", held), ("after", after)):
        log(f"  {label}: goroutines={m.get('go_goroutines')} rss_mb={m.get('rss_mb')} "
            f"ws={ {k: v for k, v in m.items() if k.startswith('novacron_websocket')} }")


def cmd_pg_restart(args) -> None:
    tokens = load_tokens()
    pid = server_pid()
    name = f"pgrestart-{int(time.time())}"
    marks = {}

    def restart(t0):
        time.sleep(args.at)
        marks["restart_begin"] = round(time.time() - t0, 2)
        if args.down > 0:
            # A longer outage: stop, stay down for --down seconds, start.
            subprocess.run(["docker", "stop", "-t", "5", PG_CONTAINER], check=True, capture_output=True)
            marks["stopped"] = round(time.time() - t0, 2)
            time.sleep(args.down)
            subprocess.run(["docker", "start", PG_CONTAINER], check=True, capture_output=True)
        else:
            subprocess.run(["docker", "restart", "-t", "5", PG_CONTAINER], check=True,
                           capture_output=True)
        marks["restart_returned"] = round(time.time() - t0, 2)
        for _ in range(120):
            if subprocess.run(["docker", "exec", PG_CONTAINER, "pg_isready", "-q"]).returncode == 0:
                break
            time.sleep(0.25)
        marks["pg_ready"] = round(time.time() - t0, 2)

    targets = mixed_targets(tokens, int(args.rate * args.duration), name)
    rec = run_vegeta(targets, args.rate, args.duration, name, pid, on_start=restart, timeout="20s")
    tl = timeline(rec["res"])
    bad = [b["s"] for b in tl if b["http_err"] + b["net_err"] > 0]
    rec.update({"kind": "pg-restart", "marks": marks, "timeline": tl,
                "error_window_s": [min(bad), max(bad)] if bad else None,
                "error_kinds": error_kinds(rec["res"]),
                "server_alive_after": proc_rss_mb(pid) is not None})
    # Recovery check: a fresh authenticated request after the drill.
    st, _ = http_json("GET", API + "/api/vms", headers={"Authorization": "Bearer " + next(iter(tokens["operator"].values()))})
    rec["post_drill_status"] = st
    append_result(rec)
    log(f"marks={marks} error_window={rec['error_window_s']} kinds={rec['error_kinds']} post={st}")
    for b in tl:
        if b["http_err"] + b["net_err"] or b["max_ms"] > 1000:
            log(f"  t={b['s']}s ok={b['ok']} http_err={b['http_err']} net_err={b['net_err']} max={b['max_ms']}ms")


def cmd_sigterm(args) -> None:
    tokens = load_tokens()
    pid = server_pid()
    name = f"sigterm-{int(time.time())}"
    marks = {}

    def term(t0):
        time.sleep(args.at)
        marks["sigterm"] = round(time.time() - t0, 3)
        os.kill(pid, 15)
        while proc_rss_mb(pid) is not None:
            time.sleep(0.05)
        marks["exited"] = round(time.time() - t0, 3)

    targets = mixed_targets(tokens, int(args.rate * args.duration), name)
    rec = run_vegeta(targets, args.rate, args.duration, name, pid, on_start=term, timeout="20s")
    rows = list(read_res(rec["res"]))
    t0 = min(r[0] for r in rows)
    # Marks are on the drill's clock (t0 taken just before vegeta's first
    # request), so a request can appear a few ms earlier than it was sent.
    term_ns = marks["sigterm"] * 1e9
    exit_ns = marks["exited"] * 1e9
    # Requests sent before SIGTERM and finished after it were in flight.
    inflight = [r for r in rows if r[0] - t0 < term_ns < r[0] - t0 + r[2]]
    sent_during_drain = [r for r in rows if term_ns <= r[0] - t0 < exit_ns]
    sent_after = [r for r in rows if r[0] - t0 >= exit_ns]
    kinds: dict[str, int] = {}
    for r in sent_during_drain:
        k = str(r[1]) if r[1] else ("conn refused" if "refused" in r[4] else r[4][-60:])
        kinds[k] = kinds.get(k, 0) + 1
    pre_bad = [r for r in rows if r[0] - t0 + r[2] < term_ns and not 200 <= r[1] < 300]
    rec.update({"kind": "sigterm", "marks": marks, "inflight_at_sigterm": len(inflight),
                "inflight_completed_with_http_response": sum(1 for r in inflight if r[1]),
                "inflight_codes": sorted({r[1] for r in inflight}),
                "inflight_errors": [r[4][-80:] for r in inflight if r[1] == 0][:5],
                "sent_during_drain": len(sent_during_drain), "drain_outcomes": kinds,
                "sent_after_exit": len(sent_after),
                "failures_before_sigterm": len(pre_bad)})
    append_result(rec)
    log(json.dumps({k: rec[k] for k in ("marks", "inflight_at_sigterm", "inflight_completed_with_http_response",
                                        "inflight_codes", "inflight_errors", "sent_during_drain",
                                        "drain_outcomes", "sent_after_exit", "failures_before_sigterm")}))


def cmd_report(args) -> None:
    rows = [json.loads(l) for l in RESULTS.read_text().splitlines()]
    rows = [r for r in rows if r.get("kind") == "load" and r.get("tag") == args.tag]
    print("| endpoint | rate | achieved/s | p50 ms | p95 ms | p99 ms | non-2xx % | codes | CPU % avg/max | RSS MB max | DB in-use avg/max | pool waits | goroutines max | load avg |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        s = r["server"]
        def g(k, f="max"):
            return s.get(k, {}).get(f, "-")
        print(f"| {r['endpoint']} | {r['rate']} | {r['throughput']} | {r['p50_ms']} | {r['p95_ms']} | "
              f"{r['p99_ms']} | {r['non2xx_pct']} | {json.dumps(r['status_codes'], separators=(',', ':'))} | "
              f"{g('cpu_pct', 'avg')}/{g('cpu_pct')} | {g('rss_mb')} | "
              f"{g('go_sql_in_use_connections', 'avg')}/{g('go_sql_in_use_connections')} | "
              f"{s.get('pool_waits', '-')} | {g('go_goroutines')} | {r['loadavg_start']}->{r['loadavg_end']} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tokens").set_defaults(fn=cmd_tokens)
    p = sub.add_parser("load")
    p.add_argument("--rates", type=int, nargs="+", default=DEFAULT_RATES)
    p.add_argument("--endpoints", nargs="+", default=ENDPOINTS, choices=ENDPOINTS)
    p.add_argument("--duration", type=float, default=60)
    p.add_argument("--pause", type=float, default=5)
    p.add_argument("--tag", default="run1")
    p.add_argument("--fresh-tokens", action="store_true")
    p.set_defaults(fn=cmd_load)
    p = sub.add_parser("soak")
    p.add_argument("--minutes", type=float, default=15)
    p.add_argument("--rate", type=int, default=100)
    p.add_argument("--settle", type=int, default=20)
    p.set_defaults(fn=cmd_soak)
    p = sub.add_parser("ws")
    p.add_argument("--count", type=int, default=500)
    p.add_argument("--path", default="/api/ws/alerts")
    p.add_argument("--origin", default="http://localhost:8092")
    p.add_argument("--hold", type=float, default=10)
    p.add_argument("--settle", type=int, default=15)
    p.set_defaults(fn=cmd_ws)
    p = sub.add_parser("pg-restart")
    p.add_argument("--rate", type=int, default=100)
    p.add_argument("--duration", type=float, default=60)
    p.add_argument("--at", type=float, default=20)
    p.add_argument("--down", type=float, default=0,
                   help="stop Postgres for this many seconds instead of a plain restart")
    p.set_defaults(fn=cmd_pg_restart)
    p = sub.add_parser("sigterm")
    p.add_argument("--rate", type=int, default=100)
    p.add_argument("--duration", type=float, default=20)
    p.add_argument("--at", type=float, default=8)
    p.set_defaults(fn=cmd_sigterm)
    p = sub.add_parser("report")
    p.add_argument("--tag", default="run1")
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
