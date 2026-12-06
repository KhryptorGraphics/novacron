# DWCP compression selector training (experimental)

Python scripts that train a classifier choosing between HDE, AMST and no
compression for a transfer. No Go code loads the trained model: the
selector in `v3/encoding/ml_compression_selector.go` uses size and entropy
thresholds plus the compression ratios it has recorded at run time.

No dataset ships with the repository, and nothing in NovaCron records the
telemetry these scripts expect. `--data-path` is required by every training
script; the only data source in the repository is
`generate_synthetic_data.py`, so any accuracy a script prints describes
synthetic data.

```bash
pip install -r requirements.txt
python3 generate_synthetic_data.py --samples 100000 --output /tmp/compression.csv --seed 42
python3 train_compression_selector_v3.py --data-path /tmp/compression.csv \
  --output /tmp/compression_selector.keras
```

| Script | Notes |
|---|---|
| `generate_synthetic_data.py` | Generates the CSV schema the trainers read (network, payload and system columns plus the label). |
| `train_compression_selector.py` | First Keras classifier. |
| `train_compression_selector_v2.py` | Ensemble variant. |
| `train_compression_selector_v3.py` | Keras classifier with optional cross-validation; validates the required columns and names any that are missing. |
