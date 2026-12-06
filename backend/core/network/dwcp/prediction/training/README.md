# DWCP bandwidth predictor training (experimental)

Python scripts that train an LSTM to forecast throughput, RTT, packet loss
and jitter, exported to ONNX for `prediction.LSTMPredictor`. No trained model
and no training data ship with the repository, and no accuracy has been
measured; `../models/model_metadata.json` only documents the input/output
schema the Go predictor expects (window 10, 6 features, 4 outputs).

Every training script requires the dataset path (`--data-path`, or `--data`
for `train_lstm.py`; `train_bandwidth_predictor.sh` takes it as its first
argument or `DATA_PATH`). Nothing in NovaCron produces a CSV these scripts
accept today:

- `prediction.DataCollector.ExportForTraining` and `export_metrics.sh` write
  `timestamp,bandwidth_mbps,latency_ms,packet_loss,jitter_ms,time_of_day,day_of_week`
  with Unix timestamps.
- `train_lstm.py` (the only script matching the Go predictor's shape) reads
  `throughput_mbps, rtt_ms, packet_loss, jitter_ms` and a
  `%Y-%m-%d %H:%M:%S` `timestamp`.
- `train_lstm_optimized.py` and `train_lstm_pytorch.py` read both the
  `throughput_mbps`/`rtt_ms` and the `bandwidth_mbps`/`latency_ms` pairs;
  `train_lstm_enhanced.py` also needs `bytes_tx`, `bytes_rx`, `retransmits`
  and `queue_depth`. Their models have a different input shape from the one
  the Go predictor loads.

Rename the exported columns and reformat the timestamps before training with
`train_lstm.py`:

```bash
pip install -r requirements.txt
python3 train_lstm.py --data /path/to/samples.csv --output ./models
```

`Dockerfile` and `docker-compose.yml` run the same trainer with the CSV
mounted at `/data/training_data.csv`.
