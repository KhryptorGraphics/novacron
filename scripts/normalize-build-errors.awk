# Normalize a Go compiler error stream into stable diagnostic signatures.
#
# Each diagnostic becomes one line:
#
#   <message> :: <file>[|<file>...]
#
# Line and column numbers are dropped (a refactor inside a file must not read
# as drift), the message text is kept verbatim, and the files involved are
# kept: a "redeclared" diagnostic also names the other declaration site on
# the following indented line, which is folded into the same signature.
#
# Output is sorted by the caller; duplicates are preserved so that a change in
# how often a diagnostic appears is visible.
BEGIN { current = "" }

# Indented lines continue the previous diagnostic.
/^[[:space:]]/ {
  if (current != "") {
    if (match($0, /^[[:space:]]*[^:[:space:]]+\.go:[0-9]+:[0-9]+:/)) {
      f = substr($0, RSTART, RLENGTH)
      sub(/^[[:space:]]+/, "", f)
      sub(/:[0-9]+:[0-9]+:.*$/, "", f)
      current = current "|" f
    }
  }
  next
}

# A primary diagnostic: file:line:col: message
/^[^:[:space:]]+\.go:[0-9]+:[0-9]+:/ {
  if (current != "") { print current; current = "" }
  msg = $0
  sub(/^[^:[:space:]]+\.go:[0-9]+:[0-9]+: /, "", msg)
  f = $0
  sub(/:[0-9]+:[0-9]+:.*$/, "", f)
  current = msg " :: " f
  next
}

{ next }

END { if (current != "") print current }
