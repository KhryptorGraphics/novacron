# consensus (library, not wired into the server)

No NovaCron binary imports this package. The api-server keeps node state in
each node's own Postgres database and coordinates nodes over HTTP; it does
not run Raft.

What is here:

- `raft.go`, `raft_storage.go`: a Raft node (leader election, log
  replication, snapshots) with persistent term/vote/log storage, covered by
  `raft_test.go` and `raft_hardening_test.go`.
- `transport.go`: an HTTP transport for RequestVote, AppendEntries and
  InstallSnapshot between Raft nodes, plus a test transport that can inject
  latency and loss. Snapshot installation only truncates the log.
- `distributed_locks.go`: TTL locks replicated through Raft, with tests.
- `membership.go`: cluster membership tracking. `DefaultHealthChecker`
  returns fixed metrics instead of probing nodes.
- `split_brain.go`: partition detection from heartbeat timing; resolution
  picks the first partition that has a leader.

It has been exercised only in unit tests within one process; it has not been
run as a multi-host cluster.
