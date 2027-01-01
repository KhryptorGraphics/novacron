"""End to end: `python -m ai_engine.bootstrap` output serves every prediction path.

Trains all four models once (small sample count) into a temporary model
directory, then loads them the way the API does at startup and asks each
service for a real prediction.
"""

import asyncio
import json

import pandas as pd
import pytest

from ai_engine import bootstrap
from ai_engine.config import MLSettings, Settings
from ai_engine.core.anomaly_detector import AnomalyDetectionService
from ai_engine.core.failure_predictor import FailurePredictionService
from ai_engine.core.resource_optimizer import ResourceOptimizationService
from ai_engine.core.workload_optimizer import WorkloadPlacementService
from ai_engine.integrations.novacron_client import fetch_metric_rows
from ai_engine.models.base import PredictionRequest


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("bootstrap-models")
    results = bootstrap.train_all(directory, samples=200, seed=7, services=list(bootstrap.SERVICES))
    assert set(results) == set(bootstrap.SERVICES)
    return directory


def _settings(model_dir) -> Settings:
    return Settings(ml=MLSettings(model_storage_path=str(model_dir)))


async def _loaded(service_cls, model_dir):
    service = service_cls(_settings(model_dir))
    await service._load_models()
    assert service.active_model is not None and service.active_model.is_trained
    return service


def test_cli_rejects_unknown_service_and_small_samples(capsys):
    with pytest.raises(SystemExit):
        bootstrap.main(["--services", "failure,bogus"])
    with pytest.raises(SystemExit):
        bootstrap.main(["--samples", "10"])
    assert "unknown service" in capsys.readouterr().err


def test_every_service_loads_exactly_its_own_model(model_dir):
    async def run():
        names = {}
        for cls in (FailurePredictionService, WorkloadPlacementService,
                    AnomalyDetectionService, ResourceOptimizationService):
            service = await _loaded(cls, model_dir)
            assert len(service.models) == 1
            names[cls.__name__] = next(iter(service.models))
        return names

    names = asyncio.run(run())
    assert names["FailurePredictionService"].startswith("failure_synthetic_")
    assert names["WorkloadPlacementService"].startswith("placement_synthetic_")
    assert names["AnomalyDetectionService"].startswith("anomaly_synthetic_")
    assert names["ResourceOptimizationService"].startswith("resource_synthetic_")


def test_failure_model_scores_hot_node_above_cool_node(model_dir):
    async def run():
        service = await _loaded(FailurePredictionService, model_dir)
        hot = await service.predict_failures(PredictionRequest(request_id="hot", features={
            "node_id": "n1", "cpu_utilization": 0.97, "memory_utilization": 0.98,
            "disk_utilization": 0.97, "network_utilization": 0.9,
            "temperature": 85.0, "network_errors": 30.0}))
        cool = await service.predict_failures(PredictionRequest(request_id="cool", features={
            "node_id": "n2", "cpu_utilization": 0.2, "memory_utilization": 0.3,
            "disk_utilization": 0.2, "network_utilization": 0.1,
            "temperature": 40.0, "network_errors": 0.0}))
        return hot, cool

    hot, cool = asyncio.run(run())
    for response in (hot, cool):
        assert response.prediction in (0, 1)
        assert abs(sum(response.probabilities.values()) - 1.0) < 1e-6
    assert hot.probabilities["failure"] > cool.probabilities["failure"]


def test_anomaly_model_separates_intrusion_from_normal_load(model_dir):
    async def run():
        service = await _loaded(AnomalyDetectionService, model_dir)
        normal = await service.detect_anomalies(PredictionRequest(request_id="n", features={
            "cpu_utilization": 0.45, "memory_utilization": 0.55, "disk_utilization": 0.35,
            "network_rx_bytes": 1.0e6, "network_tx_bytes": 8.0e5, "error_rate": 0.01,
            "failed_login_attempts": 0.0, "suspicious_network_connections": 0.0}))
        attack = await service.detect_anomalies(PredictionRequest(request_id="a", features={
            "cpu_utilization": 0.45, "memory_utilization": 0.55, "disk_utilization": 0.35,
            "network_rx_bytes": 1.0e6, "network_tx_bytes": 1.5e7, "error_rate": 0.01,
            "failed_login_attempts": 45.0, "suspicious_network_connections": 9.0}))
        return normal, attack

    normal, attack = asyncio.run(run())
    assert normal.prediction == 0
    assert attack.prediction == 1
    assert attack.metadata["anomaly_score"] > normal.metadata["anomaly_score"]
    # The reported threshold is the one that decided.
    for response in (normal, attack):
        assert (response.metadata["anomaly_score"] > response.metadata["threshold"]) \
            == bool(response.prediction)


def test_batch_anomalies_are_typed_by_what_is_high_and_counted(model_dir):
    quiet = {"cpu_utilization": 0.45, "memory_utilization": 0.55, "disk_utilization": 0.35,
             "network_rx_bytes": 1.0e6, "network_tx_bytes": 8.0e5}

    async def run():
        service = await _loaded(AnomalyDetectionService, model_dir)
        results = await service.batch_detect(pd.DataFrame([
            {**quiet, "cpu_utilization": 0.99, "memory_utilization": 0.99, "error_rate": 0.2},
            {**quiet, "network_tx_bytes": 1.5e7, "failed_login_attempts": 45.0,
             "suspicious_network_connections": 9.0},
        ]))
        return results, await service.get_anomaly_trends()

    (overload, exfiltration), trends = asyncio.run(run())
    # Ordinary byte rates are not a network anomaly.
    assert {"performance", "resource"} <= set(overload["anomaly_types"])
    assert "network" not in overload["anomaly_types"]
    assert "network" in exfiltration["anomaly_types"]
    assert "performance" not in exfiltration["anomaly_types"]
    assert trends["total_anomalies"] == 2


def test_monitoring_samples_reach_the_model_features(model_dir, monkeypatch):
    """The api-server's percent samples arrive at the monitoring models as the
    features they were trained on; what a VM row lacks is not fed as 0 or NaN."""
    rows = fetch_metric_rows(
        {"timestamp": "2026-09-26T03:00:00Z", "currentCpuUsage": 97.0,
         "currentMemoryUsage": 40.0, "currentDiskUsage": 35.0, "currentNetworkUsage": 2.5,
         "loadAverage1m": 6.0, "loadAverage5m": 5.0, "loadAverage15m": 4.0},
        [{"vmId": "vm-1", "name": "web", "status": "running",
          "cpuUsage": 83.0, "memoryUsage": 40.0}])

    def record(model, calls):
        real = model._scaler.transform

        def transform(frame):
            calls.append(frame)
            return real(frame)

        monkeypatch.setattr(model._scaler, "transform", transform)

    async def run():
        failure = await _loaded(FailurePredictionService, model_dir)
        anomaly = await _loaded(AnomalyDetectionService, model_dir)
        model = failure.active_model
        failure_inputs, anomaly_inputs, scored = [], [], []
        record(model, failure_inputs)
        record(anomaly.active_model, anomaly_inputs)
        ensemble = model._ensemble_proba
        monkeypatch.setattr(model, "_ensemble_proba",
                            lambda selected: scored.append(selected) or ensemble(selected))
        for row in rows:
            await failure.predict_failures(PredictionRequest(request_id="m", features=row))
        await anomaly.batch_detect(pd.DataFrame(rows))
        vm_input = failure_inputs[1]
        lacking = [i for i, name in enumerate(model._feature_names) if vm_input[name].isna().all()]
        return failure_inputs, anomaly_inputs[0], scored[1][0, lacking]

    failure_inputs, anomaly_input, vm_lacking_scores = asyncio.run(run())
    assert [float(frame["cpu_utilization__maximum"].iloc[0]) for frame in failure_inputs] \
        == [0.97, 0.83]
    assert list(anomaly_input["cpu_utilization"]) == [0.97, 0.83]
    assert anomaly_input["cpu_load_1min"].iloc[0] == 6.0
    assert not anomaly_input.isna().any().any()
    # Features a VM row cannot supply score at the training median (scaled 0).
    assert len(vm_lacking_scores) and not vm_lacking_scores.any()


def test_placement_ranks_every_feasible_node(model_dir):
    async def run():
        service = await _loaded(WorkloadPlacementService, model_dir)
        workload = {"workload_id": "w1", "cpu_cores": 4, "memory_gb": 8,
                    "storage_gb": 100, "workload_type": "web_server"}
        nodes = [
            {"node_id": "idle", "cpu_cores_available": 64, "memory_available": 256,
             "storage_available": 4000, "cpu_utilization": 0.1, "memory_utilization": 0.1,
             "network_latency": 1.0, "datacenter_location": "dc-a"},
            {"node_id": "busy", "cpu_cores_available": 8, "memory_available": 16,
             "storage_available": 200, "cpu_utilization": 0.9, "memory_utilization": 0.9,
             "network_latency": 30.0, "datacenter_location": "dc-b"},
        ]
        return await service.optimize_placement(workload, nodes)

    candidates = asyncio.run(run())
    assert [c.node_id for c in candidates] == ["idle", "busy"]
    assert candidates[0].score > candidates[1].score


def test_resource_model_recommends_for_idle_oversized_vm(model_dir):
    async def run():
        service = await _loaded(ResourceOptimizationService, model_dir)
        return await service.optimize_single_workload({
            "workload_id": "vm-1", "cpu_cores": 32, "memory_gb": 128, "storage_gb": 500,
            "cpu_utilization": 0.04, "memory_utilization": 0.05, "storage_utilization": 0.1,
            "cost_per_hour": 2.0, "workload_type": "web_server"})

    recommendation = asyncio.run(run())
    assert recommendation is not None
    body = recommendation.to_dict()
    # The API returns this dict as JSON; numpy scalars would make it a 500.
    assert json.loads(json.dumps(body)) == body
    assert body["action"]
    assert 0.0 <= body["confidence"] <= 1.0


def test_model_dir_is_confined_to_the_model_root(tmp_path):
    root = tmp_path / "models"
    root.mkdir()
    (root / "staging").mkdir()
    (tmp_path / "outside").mkdir()
    (root / "escape").symlink_to(tmp_path / "outside")
    (root / "file.joblib").write_text("x")

    assert bootstrap.resolve_model_dir(None, str(root)) == root.resolve()
    assert bootstrap.resolve_model_dir(str(root / "staging"), str(root)) == (root / "staging").resolve()
    assert bootstrap.resolve_model_dir(str(root / "new"), str(root)) == (root / "new").resolve()
    for bad in (str(tmp_path / "outside"), str(root / ".." / "outside"), str(root / "escape"),
                str(root / "file.joblib")):
        with pytest.raises(ValueError):
            bootstrap.resolve_model_dir(bad, str(root))


def test_cli_refuses_model_dir_outside_the_model_root(tmp_path, monkeypatch, capsys):
    root = tmp_path / "models"
    monkeypatch.setenv("ML_MODEL_STORAGE_PATH", str(root))
    with pytest.raises(SystemExit):
        bootstrap.main(["--model-dir", str(tmp_path / "elsewhere"), "--services", "failure"])
    assert "outside the model root" in capsys.readouterr().err
    assert not (tmp_path / "elsewhere").exists()


def test_placement_failure_log_is_one_line(model_dir, caplog):
    async def run():
        service = await _loaded(WorkloadPlacementService, model_dir)
        workload = {"workload_id": "w1", "cpu_cores": 4, "memory_gb": 8,
                    "storage_gb": 100, "workload_type": "web_server"}
        nodes = [{"node_id": "n1\nCRITICAL forged record\r", "cpu_cores_available": object(),
                  "memory_available": 256, "storage_available": 4000}]
        return await service.optimize_placement(workload, nodes)

    with caplog.at_level("WARNING", logger="ai_engine.core.workload_optimizer"):
        assert asyncio.run(run()) == []
    messages = [r.getMessage() for r in caplog.records if "Failed to evaluate node" in r.getMessage()]
    assert messages and all("\n" not in m and "\r" not in m for m in messages)
    assert "n1 CRITICAL forged record" in messages[0]
