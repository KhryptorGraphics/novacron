# multicloud (library, not wired into the server)

No NovaCron binary imports this package. It sketches importing, exporting
and costing VMs across AWS, Azure and GCP. It has never been run against a
cloud account; doing so needs paid credentials, which the project does not
use.

| File | Real vs simulated |
|---|---|
| `aws_integration.go` | Uses the AWS SDK for instance discovery, CloudWatch metrics and S3 listing. Import/export, snapshot transfer and VM creation are placeholders (`ami-placeholder`). |
| `azure_integration.go`, `gcp_integration.go` | Discovery, metrics, migration and lifecycle calls are placeholders that do not call the cloud SDKs. |
| `orchestrator.go` | Provider selection and placement logic; launching an instance on any provider is a placeholder. |
| `cost_optimizer.go` | Recommendation logic over tracked costs; savings and idle detection are simulated and reserved-instance prices are fixed placeholders. |
| `disaster_recovery.go` | DR plan bookkeeping; synchronous, asynchronous and scheduled replication and health monitoring are placeholders. |
| `config.go` | Configuration types and defaults. |
| `abstraction/` | A `CloudProvider` interface and an AWS implementation of VM create/start/stop/list; networking, storage, snapshots and most other operations return "not implemented". |

`phase7_integration_test.go` exercises the in-memory logic only.
