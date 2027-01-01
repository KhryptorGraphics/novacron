# NovaCron AI Operations Engine

A FastAPI service with four model-backed services: failure prediction,
workload placement, anomaly detection and resource optimization. Nothing
NovaCron ships calls it: the api-server does not use
`backend/core/scheduler`, whose optional HTTP client for the engine no shipped
binary turns on. The engine only reads the api-server's monitoring routes.

A fresh deployment has **no trained model**. The engine still starts and
answers `/health`; prediction routes answer 503 until a model exists. Train
real models from your fleet history, or bootstrap placeholder models from
synthetic data (below).

## Run it

Python 3.13. The container installs the hashed, wheel-only lock:

```bash
cd ai-engine
uv venv --python 3.13 .venv
VIRTUAL_ENV=.venv uv pip install --only-binary :all: --require-hashes -r requirements.lock
.venv/bin/python -m ai_engine.api.main          # 127.0.0.1:8093
```

Development with auto-reload: `uvicorn ai_engine.api.main:app --reload --port 8093`.

The image (`ai-engine/Dockerfile`) runs `python -m ai_engine.api.main` as uid
1000 and stores models in `/var/lib/novacron/ai-models`. The root
`docker-compose.yml` defines the `ai-engine` service.

## Bootstrap models

```bash
python -m ai_engine.bootstrap                     # writes to ML_MODEL_STORAGE_PATH
ML_MODEL_STORAGE_PATH=/tmp/models python -m ai_engine.bootstrap --samples 1500 --services failure,anomaly
```

This trains one model per service on deterministic synthetic telemetry (hot,
error-prone nodes fail; idle VMs are oversized; intrusions show failed logins
and outbound bursts) and writes one `*.joblib` file each. Restart the engine
to load them; `/health` then reports every service `healthy` and `/ready`
answers 200. In a container:

```bash
docker compose exec ai-engine python -m ai_engine.bootstrap && docker compose restart ai-engine
```

The synthetic models are placeholders, not a forecast of a real fleet.
Validation metrics on the synthetic hold-out set with the defaults (2000
samples, seed 42): failure accuracy 0.91 / AUC 0.94, anomaly accuracy 1.00 /
F1 1.00 (decision threshold fitted on the training labels; the injected
anomalies are easy to separate), placement R² 0.61 overall, resource R² 0.98
overall. That run took 12 minutes on a busy 20-core host; `--samples 300`
takes about 1.5 minutes.

## Monitoring loops

With a failure or anomaly model loaded, the engine logs in to the api-server
(`NOVACRON_*`) and scores the host and VM samples of `/api/v1/monitoring/*`:
`cpu_utilization`, `memory_utilization` and `disk_utilization` as 0-1
fractions, plus the host's `cpu_load_1min`/`5min`/`15min`. A metric a row
lacks (VM rows have no disk or load) is scored as a typical value. Predicted
failures and anomalies go to the engine log only; no alert is raised in
NovaCron. Detected anomalies (from the loop, `/anomaly/detect` and
`/anomaly/batch`) are counted by `/anomaly/trends` until the engine restarts;
its `trend` compares the two halves of the requested window (of the time since
start, if that is shorter).

## Health and readiness

| Route | Answers |
|---|---|
| `GET /health` | Liveness. 200 while the server runs. `status` is `healthy` when every service has a trained model, otherwise `degraded` with a `message`; `services.<name>.status` is `healthy`, `no_model` or `not_initialized`. The container `HEALTHCHECK` uses it. |
| `GET /ready` | Readiness. 200 `{"ready": true, ...}` when every prediction route can answer, 503 otherwise; `predictions_available` lists each service. |
| `GET /metrics` | Prometheus text; `ai_engine_active_models{model_type}` is 1 per service with a trained model. |

Prediction routes without a model answer
`503 {"detail": "no trained <service> model is loaded; ..."}`.

## Access control

| Route | Without `SECURITY_API_KEY` | With `SECURITY_API_KEY` |
|---|---|---|
| `/`, `/health`, `/ready`, `/metrics`, `/docs`, `/openapi.json` | open | open |
| every `/api/*` route | loopback callers only (403 otherwise) | header `X-API-Key: <key>` required (401 otherwise) |

`/api/*` routes run the models (CPU), list models, and switch the active
model (`POST /api/v1/models/{service}/activate`). No route trains, uploads or
writes files. One request may score at most `ML_MAX_REQUEST_ITEMS` rows
(placement batches count workloads x nodes); larger requests get 413. Error
replies carry a fixed message; details go to the engine log.

The server binds `AI_ENGINE_HOST` (default `127.0.0.1`). To serve other
containers set `AI_ENGINE_HOST=0.0.0.0` **and** `SECURITY_API_KEY`.

Model files are pickles, and unpickling runs code. With
`ML_MODEL_SIGNING_KEY` set, the engine signs every model file it writes
(HMAC-SHA256 over the service type and the pickle) and refuses unsigned or
mismatching files before unpickling them. Without the key, the model
directory is the trust boundary: only the engine's user may write it.
`ENVIRONMENT=production` refuses to start without `SECURITY_API_KEY`,
`ML_MODEL_SIGNING_KEY` and a non-placeholder `NOVACRON_PASSWORD`.

## API

All bodies are JSON; send `X-API-Key` when a key is configured.

```bash
H='-H Content-Type:application/json -H X-API-Key:'"$SECURITY_API_KEY"

# Failure prediction: one node snapshot
curl -s $H localhost:8093/api/v1/failure/predict -d '{"request_id":"r1","features":{
  "node_id":"node-1","cpu_utilization":0.85,"memory_utilization":0.92,"disk_utilization":0.78,
  "network_utilization":0.4,"temperature":67.5,"network_errors":15}}'

# Anomaly detection
curl -s $H localhost:8093/api/v1/anomaly/detect -d '{"request_id":"r2","features":{
  "cpu_utilization":0.45,"memory_utilization":0.55,"disk_utilization":0.35,
  "network_rx_bytes":1000000,"network_tx_bytes":15000000,"error_rate":0.01,
  "failed_login_attempts":45,"suspicious_network_connections":9}}'
curl -s $H localhost:8093/api/v1/anomaly/batch -d '[{"cpu_utilization":0.4}, {"cpu_utilization":0.99}]'

# Workload placement: one workload against candidate nodes (ranked)
curl -s $H localhost:8093/api/v1/placement/optimize -d '{
  "workload_request":{"workload_id":"web-1","cpu_cores":4,"memory_gb":8,"storage_gb":100,"workload_type":"web_server"},
  "available_nodes":[{"node_id":"n1","cpu_cores_available":64,"memory_available":256,"storage_available":4000,
                      "cpu_utilization":0.1,"memory_utilization":0.1,"network_latency":1.0}]}'
# /api/v1/placement/batch takes {"workload_requests":[...],"available_nodes":[...]}

# Resource optimization (objective: balanced, cost, performance, efficiency, sustainability)
curl -s $H 'localhost:8093/api/v1/resource/optimize-single?objective=balanced' -d '{
  "workload_id":"vm-1","cpu_cores":32,"memory_gb":128,"storage_gb":500,"cpu_utilization":0.04,
  "memory_utilization":0.05,"storage_utilization":0.1,"cost_per_hour":2.0,"workload_type":"web_server"}'
# /api/v1/resource/optimize takes a JSON array of such workloads
```

Model management: `GET /api/v1/failure/models`,
`POST /api/v1/models/{failure|placement|anomaly|resource}/activate?model_id=...`,
`GET /api/v1/models/{service}/performance?model_id=...`. Trends:
`GET /api/v1/anomaly/trends?hours=24`, `GET /api/v1/resource/summary?hours=24`
(1..8784 hours).

## Configuration

Settings come from environment variables, then from `.env` in the working
directory; see `.env.example`. Prefixes: `ML_` (models), `SECURITY_` (API key,
CORS), `NOVACRON_` (api-server URL and the service account the monitoring
loops log in with; `NOVACRON_USERNAME` is that account's email),
`MONITORING_` (logging, loop interval); server: `AI_ENGINE_HOST`,
`AI_ENGINE_PORT`, `WORKERS`, `ENVIRONMENT`. The engine uses no database or
Redis.

## Tests

```bash
.venv/bin/python -m pytest -q --no-cov
```

`tests/test_bootstrap.py` trains all four models on a small synthetic set and
checks a real prediction from each service, so the suite takes a few minutes.

## Dependencies

`requirements.txt` composes `requirements-core.txt`, `requirements-ml.txt` and
`requirements-dev.txt`; `requirements.lock` is the hashed lock the image
installs. After changing a requirements file, regenerate it with:

```bash
uv pip compile requirements.txt --universal --python-version 3.13 \
  --generate-hashes --no-build --no-header -o requirements.lock
```
