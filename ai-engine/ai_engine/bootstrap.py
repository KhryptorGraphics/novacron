"""Train the four engine models on generated data and write them to disk.

A fresh deployment has no model files, so every prediction route answers 503.
This command fills the model directory with one model per service, trained on
deterministic synthetic telemetry, so the engine can serve predictions until
models trained on real history replace them::

    python -m ai_engine.bootstrap                  # ML_MODEL_STORAGE_PATH
    ML_MODEL_STORAGE_PATH=/tmp/models python -m ai_engine.bootstrap --samples 1500

``--model-dir`` must be ML_MODEL_STORAGE_PATH or a directory inside it: the
engine loads models only from ML_MODEL_STORAGE_PATH, so to write elsewhere set
that variable for both this command and the engine.

The engine loads model files at startup; restart it afterwards. The synthetic
data encodes plausible relations (hot, error-prone nodes fail; idle VMs are
oversized) but it is not observed history, so treat these models as a
placeholder rather than a forecast of a real fleet.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .config import get_settings
from .models.base import BaseMLModel, ModelMetadata, ModelType
from .utils.clock import utc_now

logger = logging.getLogger("ai_engine.bootstrap")

SERVICES = ("failure", "placement", "anomaly", "resource")

_WORKLOAD_TYPES = ["web_server", "database", "ml_training", "batch", "cache"]


def failure_dataset(samples: int, rng: np.random.Generator) -> pd.DataFrame:
    """Node snapshots labelled 1 when the node fails within the horizon."""
    temperature = rng.normal(50.0, 9.0, samples)
    network_errors = rng.poisson(3.0, samples).astype(float)
    cpu = np.clip(rng.normal(0.55, 0.2, samples), 0.0, 1.0)
    memory = np.clip(rng.normal(0.6, 0.18, samples), 0.0, 1.0)
    disk = np.clip(rng.normal(0.45, 0.2, samples), 0.0, 1.0)
    network = np.clip(rng.normal(0.3, 0.15, samples), 0.0, 1.0)
    risk = (
        0.09 * (temperature - 60.0)
        + 0.25 * (network_errors - 6.0)
        + 3.0 * (memory - 0.85)
        + 2.0 * (disk - 0.85)
        + rng.normal(0.0, 0.6, samples)
    )
    # The riskiest 15% of snapshots fail within the horizon: a rare but
    # learnable class, present at every sample count the CLI accepts (>= 200).
    label = (risk > np.quantile(risk, 0.85)).astype(int)
    return pd.DataFrame({
        # One snapshot per series: the predict route scores a single row, so
        # the model is trained on single-row series too.
        "node_id": [f"snapshot-{i:05d}" for i in range(samples)],
        "cpu_utilization": cpu,
        "memory_utilization": memory,
        "disk_utilization": disk,
        "network_utilization": network,
        "temperature": temperature,
        "network_errors": network_errors,
        "failure_label": label,
    })


def placement_dataset(samples: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Workload/node pairs with the outcome observed after placement."""
    cpu_cores = rng.integers(1, 17, samples).astype(float)
    memory_gb = rng.integers(1, 65, samples).astype(float)
    storage_gb = rng.integers(10, 1001, samples).astype(float)
    cores_avail = rng.integers(2, 65, samples).astype(float)
    mem_avail = rng.integers(4, 257, samples).astype(float)
    storage_avail = rng.integers(100, 4001, samples).astype(float)
    cpu_util = rng.uniform(0.05, 0.95, samples)
    mem_util = rng.uniform(0.05, 0.95, samples)
    latency = rng.uniform(0.5, 40.0, samples)
    X = pd.DataFrame({
        "cpu_cores": cpu_cores,
        "memory_gb": memory_gb,
        "storage_gb": storage_gb,
        "workload_type": rng.choice(_WORKLOAD_TYPES, samples),
        "cpu_cores_available": cores_avail,
        "memory_available": mem_avail,
        "storage_available": storage_avail,
        "cpu_utilization": cpu_util,
        "memory_utilization": mem_util,
        "network_latency": latency,
        "datacenter_location": rng.choice(["dc-a", "dc-b", "dc-c"], samples),
    })
    headroom = np.clip(1.0 - cpu_cores / cores_avail, 0.0, 1.0) * (1.0 - cpu_util)
    y = pd.DataFrame({
        "throughput": 1000.0 * headroom + rng.normal(0.0, 20.0, samples),
        "latency": latency * (1.0 + cpu_util) + rng.normal(0.0, 1.0, samples),
        "reliability": np.clip(0.99 - 0.1 * cpu_util - 0.05 * mem_util
                               + rng.normal(0.0, 0.01, samples), 0.0, 1.0),
        "resource_efficiency": np.clip(0.5 * headroom + 0.5 * (1.0 - mem_util)
                                       + rng.normal(0.0, 0.03, samples), 0.0, 1.0),
        "power_consumption": 80.0 + 8.0 * cpu_cores * (0.3 + cpu_util)
                             + rng.normal(0.0, 5.0, samples),
    })
    return X, y


def anomaly_dataset(samples: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.Series]:
    """Host metrics with roughly 5% labelled anomalies (load or intrusion).

    Rows also carry what the monitoring loop reports, timestamps and load
    averages, so that a real host is not anomalous just for having them.
    """
    rows = pd.DataFrame({
        "cpu_utilization": np.clip(rng.normal(0.45, 0.12, samples), 0.0, 1.0),
        "memory_utilization": np.clip(rng.normal(0.55, 0.1, samples), 0.0, 1.0),
        "disk_utilization": np.clip(rng.normal(0.35, 0.1, samples), 0.0, 1.0),
        "network_rx_bytes": rng.normal(1.0e6, 1.5e5, samples).clip(0.0),
        "network_tx_bytes": rng.normal(8.0e5, 1.2e5, samples).clip(0.0),
        "error_rate": rng.uniform(0.0, 0.02, samples),
        "failed_login_attempts": rng.poisson(0.5, samples).astype(float),
        "suspicious_network_connections": np.zeros(samples),
    })
    label = np.zeros(samples, dtype=int)
    anomalous = rng.choice(samples, size=max(2, samples // 20), replace=False)
    half = len(anomalous) // 2
    load, intrusion = anomalous[:half], anomalous[half:]
    rows.loc[load, "cpu_utilization"] = rng.uniform(0.95, 1.0, len(load))
    rows.loc[load, "memory_utilization"] = rng.uniform(0.93, 1.0, len(load))
    rows.loc[load, "error_rate"] = rng.uniform(0.1, 0.3, len(load))
    rows.loc[intrusion, "failed_login_attempts"] = rng.integers(20, 60, len(intrusion)).astype(float)
    rows.loc[intrusion, "suspicious_network_connections"] = rng.integers(3, 12, len(intrusion)).astype(float)
    rows.loc[intrusion, "network_tx_bytes"] = rng.uniform(5.0e6, 2.0e7, len(intrusion))
    label[anomalous] = 1

    # A child stream, so the draws above and the other datasets stay the same.
    monitored = rng.spawn(1)[0]
    rows["timestamp"] = pd.Timestamp("2026-01-05", tz="UTC") + pd.to_timedelta(
        monitored.integers(0, 7 * 24 * 3600, samples), unit="s")
    # Load follows CPU use times the core count; overloaded hosts queue more.
    load_1min = (rows["cpu_utilization"] * monitored.choice([4.0, 8.0, 16.0, 32.0], samples)
                 * monitored.uniform(0.7, 1.3, samples))
    load_1min.loc[load] *= monitored.uniform(1.5, 3.0, len(load))
    rows["cpu_load_1min"] = load_1min
    rows["cpu_load_5min"] = load_1min * monitored.uniform(0.9, 1.1, samples)
    rows["cpu_load_15min"] = load_1min * monitored.uniform(0.9, 1.1, samples)
    return rows, pd.Series(label, name="is_anomaly")


def resource_dataset(samples: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Workload allocations with cost and outcome measurements."""
    cpu_cores = rng.integers(1, 33, samples).astype(float)
    memory_gb = rng.integers(1, 129, samples).astype(float)
    storage_gb = rng.integers(10, 2001, samples).astype(float)
    cpu_util = rng.uniform(0.02, 0.98, samples)
    mem_util = rng.uniform(0.02, 0.98, samples)
    storage_util = rng.uniform(0.05, 0.95, samples)
    cost_per_hour = 0.04 * cpu_cores + 0.005 * memory_gb + 0.0001 * storage_gb
    X = pd.DataFrame({
        "cpu_cores": cpu_cores,
        "memory_gb": memory_gb,
        "storage_gb": storage_gb,
        "cpu_utilization": cpu_util,
        "memory_utilization": mem_util,
        "storage_utilization": storage_util,
        "cost_per_hour": cost_per_hour,
        "workload_type": rng.choice(_WORKLOAD_TYPES, samples),
    })
    used = (cpu_util + mem_util) / 2.0
    y = pd.DataFrame({
        "cost": cost_per_hour * 730.0 + rng.normal(0.0, 2.0, samples),
        "performance": np.clip(1.0 - np.maximum(cpu_util, mem_util) ** 3
                               + rng.normal(0.0, 0.03, samples), 0.0, 1.0),
        "efficiency": np.clip(used + rng.normal(0.0, 0.03, samples), 0.0, 1.0),
        "sustainability": np.clip(used * 0.8 + 0.2 - 0.002 * cpu_cores
                                  + rng.normal(0.0, 0.03, samples), 0.0, 1.0),
        "resource_utilization": np.clip(used + rng.normal(0.0, 0.02, samples), 0.0, 1.0),
    })
    return X, y


def _model(cls: type, model_id: str, model_type: ModelType) -> BaseMLModel:
    return cls(ModelMetadata(model_id=model_id, model_type=model_type, version="1.0.0"))


def train_all(
    model_dir: Path,
    samples: int,
    seed: int,
    services: List[str],
) -> Dict[str, Dict[str, object]]:
    """Train and save one model per requested service; return their metrics."""
    from .core.anomaly_detector import AnomalyDetectionModel
    from .core.failure_predictor import FailurePredictionModel
    from .core.resource_optimizer import ResourceOptimizationModel
    from .core.workload_optimizer import WorkloadPlacementModel

    model_dir.mkdir(parents=True, exist_ok=True)
    stamp = utc_now().strftime("%Y%m%d%H%M%S")
    rng = np.random.default_rng(seed)

    def failure() -> tuple[BaseMLModel, Dict[str, float]]:
        data = failure_dataset(samples, rng)
        model = _model(FailurePredictionModel, f"failure_synthetic_{stamp}", ModelType.FAILURE_PREDICTION)
        metrics = model.train(data.drop(columns=["failure_label"]), data["failure_label"])
        return model, metrics

    def placement() -> tuple[BaseMLModel, Dict[str, float]]:
        X, y = placement_dataset(samples, rng)
        model = _model(WorkloadPlacementModel, f"placement_synthetic_{stamp}", ModelType.WORKLOAD_PLACEMENT)
        return model, model.train(X, y)

    def anomaly() -> tuple[BaseMLModel, Dict[str, float]]:
        X, y = anomaly_dataset(samples, rng)
        model = _model(AnomalyDetectionModel, f"anomaly_synthetic_{stamp}", ModelType.ANOMALY_DETECTION)
        return model, model.train(X, y)

    def resource() -> tuple[BaseMLModel, Dict[str, float]]:
        X, y = resource_dataset(samples, rng)
        model = _model(ResourceOptimizationModel, f"resource_synthetic_{stamp}", ModelType.RESOURCE_OPTIMIZATION)
        return model, model.train(X, y)

    trainers: Dict[str, Callable[[], tuple[BaseMLModel, Dict[str, float]]]] = {
        "failure": failure,
        "placement": placement,
        "anomaly": anomaly,
        "resource": resource,
    }

    results: Dict[str, Dict[str, object]] = {}
    for name in services:
        model, metrics = trainers[name]()
        path = model_dir / f"{model.metadata.model_id}.joblib"
        model.save_model(str(path))
        results[name] = {"model_id": model.metadata.model_id, "path": str(path),
                         "metrics": {k: float(v) for k, v in metrics.items()}}
        logger.info("trained %s -> %s", name, path)
    return results


def resolve_model_dir(requested: Optional[str], model_root: str) -> Path:
    """Return the directory to write models to, confined to the model root.

    `requested` (``--model-dir``) is resolved against the working directory
    and must be `model_root` itself or a directory below it; symlinks and
    ``..`` cannot lead outside. Raises ValueError otherwise.
    """
    root = Path(model_root).resolve()
    if requested is None:
        target = root
    else:
        target = Path(requested).resolve()
        if target != root and not target.is_relative_to(root):
            raise ValueError(f"--model-dir {target} is outside the model root {root} "
                             "(ML_MODEL_STORAGE_PATH); set ML_MODEL_STORAGE_PATH to "
                             "write models elsewhere")
    if target.exists() and not target.is_dir():
        raise ValueError(f"model directory {target} exists and is not a directory")
    return target


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ai_engine.bootstrap",
        description="Train every engine model on synthetic telemetry and save it.",
    )
    parser.add_argument("--model-dir", default=None,
                        help="model directory: ML_MODEL_STORAGE_PATH (the default) "
                             "or a directory inside it")
    parser.add_argument("--samples", type=int, default=2000,
                        help="rows generated per model (default 2000, minimum 200)")
    parser.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    parser.add_argument("--services", default=",".join(SERVICES),
                        help="comma-separated subset of: " + ", ".join(SERVICES))
    args = parser.parse_args(argv)

    services = [s.strip() for s in args.services.split(",") if s.strip()]
    unknown = sorted(set(services) - set(SERVICES))
    if unknown or not services:
        parser.error(f"unknown service(s): {', '.join(unknown) or '(none given)'}")
    if args.samples < 200:
        parser.error("--samples must be at least 200")

    try:
        model_dir = resolve_model_dir(args.model_dir, get_settings().ml.model_storage_path)
    except ValueError as exc:
        parser.error(str(exc))

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    results = train_all(model_dir, args.samples, args.seed, services)
    for name, result in results.items():
        metrics = ", ".join(f"{k}={v:.3f}" for k, v in sorted(result["metrics"].items()))
        print(f"{name}: {result['model_id']} -> {result['path']} ({metrics})")
    print("Restart the engine to load the new models.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
