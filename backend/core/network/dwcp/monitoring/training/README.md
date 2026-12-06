# DWCP monitoring model training (experimental)

Python scripts that train anomaly-detection models for the DWCP monitoring
package. Nothing in NovaCron loads their output: the Go
`monitoring.IsolationForestModel` trains its own trees in-process and ignores
`modelPath`, and no `.onnx` file named in `monitoring.DefaultDetectorConfig`
exists.

No dataset ships with the repository. Every script except
`train_isolation_forest.py --data <csv>` generates synthetic data and reports
metrics measured on that synthetic data only.

| Script | Input | Output |
|---|---|---|
| `train_isolation_forest.py` | `--data <labelled.csv>`, or `--synthetic` | `--output` (default `../models`), `--report` |
| `train_isolation_forest_fast.py`, `train_node_reliability_tuned.py`, `train_isolation_forest_aggressive.py` | synthetic only | `--output`, `--report` |
| `train_lstm_autoencoder.py` (TensorFlow), `train_lstm_pytorch.py` (PyTorch) | synthetic only | `--output <dir>` (required): model, plots and `consensus_latency_eval.md` |

`../models/*.pkl` and its JSON files were produced by
`train_isolation_forest.py` on synthetic data. On that data the isolation
forest did not reach the 98% recall / <5% false-positive target.

Labelled CSV columns for `--data`:

```
timestamp, node_id, region, az, error_rate, timeout_rate, latency_p50,
latency_p99, sla_violations, connection_failures, packet_loss_rate,
cpu_usage, memory_usage, disk_io, dwcp_mode, network_tier, label
```

Install dependencies with `pip install -r requirements.txt`.
