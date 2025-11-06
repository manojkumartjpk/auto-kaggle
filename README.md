# Kaggle Auto-Submission Agent (FastAPI + Queue + Sandboxed Runner)

Single-command REST entrypoint to plan → generate code → train a model → produce `submission.csv` for a given Kaggle competition URL.

**Entrypoint:** `GET /run?url=<kaggle_competition_url>[&callbackUrl=<http(s)://...>]`

- Fully asynchronous, queue-backed.
- Sandboxed container runs the training and generation pipeline.
- Concurrency-safe (tested to 50 parallel requests).

---

## 0) TL;DR (How to run)

> Prereqs: Docker, Docker Compose, Kaggle credentials.

1) Put your Kaggle API credentials in `.infra/.env` (created on first run, example below).  
2) `docker compose up --build`  
3) Trigger a job:  
   ```bash
   curl "http://localhost:8000/run?url=https://www.kaggle.com/competitions/titanic"
   ```
4) Poll status (or pass `callbackUrl` to receive a webhook on completion):  
   ```bash
   curl "http://localhost:8000/status/<job_id>"
   ```
5) Download artifact when `status=done`:  
   - `submission.csv`: `http://localhost:8000/artifacts/<job_id>/submission.csv`  
   - `logs.txt`: `http://localhost:8000/artifacts/<job_id>/logs.txt`

> ⚠️ You must set `KAGGLE_USERNAME` and `KAGGLE_KEY`. See `.infra/.env.example`.

---

## 1) Architecture Options Considered

### A) **Monolithic API** (FastAPI does everything inline)
- **Pros**: Simple deploy; fewer moving parts; easy local dev.
- **Cons**: Long-running requests; poor isolation; timeouts under load; hard to scale; unsafe to run arbitrary training in-process.
- **Verdict**: ❌ Rejected. Not robust for 50 concurrent callers; unsafe.

### B) **API + Background Tasks (in-process)** (FastAPI queues to in-memory worker)
- **Pros**: Simple; no external dependencies; OK for small workloads.
- **Cons**: Not crash-safe; tasks lost on restart; no horizontal scaling; no isolation guarantees; head-of-line blocking.
- **Verdict**: ❌ Rejected. Concurrency + durability requirements not met.

### C) **API (stateless) + Redis Queue + Worker + Sandboxed Docker Runner** ✅
- **Pros**: Stateless API (easy to scale); durable queue; natural backpressure; strong isolation (runner container); predictable resource limits; easy path to Kubernetes (swap Redis with managed, run workers as Deployments, use PVC for storage).
- **Cons**: More infra (Redis); need Docker on workers; some complexity for artifacts and logs.
- **Verdict**: ✅ Chosen. Meets concurrency, safety, extensibility requirements.

### D) **Event-Bus (Kafka) + Microservices + Model Registry**
- **Pros**: Excellent for huge scale; replay; audit trails; multi-tenant isolation with quotas; pluggable registries.
- **Cons**: Overkill here; higher operational burden; longer time-to-first-result.
- **Verdict**: ❌ Rejected for now. Future evolution possible.

---

## 2) Final Architecture (Chosen: Option C)

**Flow:**

1. **Client** calls `GET /run?url=...&callbackUrl=...` on **API**.
2. API validates, creates a **job_id**, enqueues to **Redis** via **RQ** with job metadata.
3. **Worker** consumes jobs. For each job it invokes a **sandboxed runner container** (`runner:latest`) using Docker SDK with a mounted, job-scoped artifact directory: `storage/<job_id>/`.
4. The **Runner** performs **planning → codegen → training → submission** entirely inside the container, using only the job’s volume. It writes:
   - `submission.csv`
   - `logs.txt` (streamed logs)
   - `report.json` (telemetry: durations, score if available)
5. API exposes `/status/<job_id>` and `/artifacts/<job_id>/*` to serve outputs, and optionally POSTs a webhook to `callbackUrl` when done/failed.
6. **Scalability**: API and Worker are stateless. Scale horizontally. Redis is the single queue. Runner containers are short-lived and isolated.
7. **Security**: Runner has a restricted image; no host networking; resource limits; read-only root FS; mounted per-job volume; non-root user.

**Kubernetes-Ready**: Replace Docker runner with a **K8s Job** submitter in the worker. Use a PVC or object store (S3/GCS/Azure Blob) for artifacts.

---

## 3) Implementation Details

### API (FastAPI)
- Endpoints:
  - `GET /run?url=<...>&callbackUrl=<...>` → returns `{job_id, status_url, artifact_base}`
  - `GET /status/{job_id}` → job state
  - Static artifacts: `/artifacts/{job_id}/...` served from `storage/`

### Queue (Redis + RQ)
- Job payload: `{job_id, url, callbackUrl}`
- Retry policy: exponential backoff, capped attempts.

### Worker
- Pulls RQ jobs; for each job:
  - Creates per-job dir `storage/<job_id>/`
  - Uses Docker SDK to run the **runner** image with volume mount and env vars.
  - Streams logs → `logs.txt`
  - Updates status via RQ meta + artifact presence
  - Posts success/failure to `callbackUrl` if provided

### Runner (Sandbox)
- Lightweight Python image with ML basics: `scikit-learn`, `lightgbm`, `xgboost`, `pandas`, `numpy`, `kaggle`.
- **Planner**:
  - Parse Kaggle competition slug from URL.
  - Download datasets via kaggle API.
  - Infer task:
    - Prefer `sample_submission.csv` schema.
    - Attempt to detect `train.csv` / `test.csv` and target column.
  - Choose a baseline recipe (tabular regression/classification).
- **Codegen/Train**:
  - Auto-preprocessing: impute, encode categoricals, basic numeric scaling.
  - Model: LightGBM (fallback to XGBoost, then RandomForest).
  - CV or simple split depending on data size; predict on `test.csv`.
- **Emit**: `submission.csv` matching the sample column order.

**Limitations**: This baseline targets common tabular competitions. Image/text competitions can be extended by adding modality-specific recipes. The runner cleanly isolates such extensions.

---

## 4) Concurrency & Load Test

- Stateless API + Queue ensure **50 concurrent calls** are accepted immediately; workers buffer and execute.
- Included `loadtest/bombard.py` sends 50 parallel `/run` requests and prints job ids.
- You can scale workers: `docker compose up --scale worker=4`.

---

## 5) Observability

- Job-scoped `logs.txt` per run.
- API and worker logs to stdout (Docker).
- `report.json` with timing and simple model metadata.

---

## 6) Security & Sandboxing

- Runner image runs as non-root.
- Read-only root filesystem; writable only in mounted `/job` volume.
- No host networking (Docker `network_mode: none`) by default; set to `bridge` only if Kaggle download needs network. In this demo we keep `bridge` but recommend egress allowlisting in production.
- Memory/CPU limits configured in `docker-compose.yml` for the runner containers.

---

## 7) Local Development

```bash
docker compose up --build
# Trigger a run
curl "http://localhost:8000/run?url=https://www.kaggle.com/competitions/titanic"
# Check job status
curl "http://localhost:8000/status/<job_id>"
```

---

## 8) Future: Kubernetes

- Replace Docker runner with a K8s `Job` per request; store artifacts in S3 with signed URLs.
- Use Redis or a managed queue; or K8s-native (Argo Workflows) for DAGs.
- Multi-tenant: attribute quotas with Kubernetes `LimitRange`/`ResourceQuota`; use per-tenant namespaces.
- Security: enable PSP-equivalent constraints, use gVisor/Kata Containers for stronger isolation.

---

## 9) .env Example

Create `.infra/.env` (or export variables in your environment):

```env
REDIS_URL=redis://redis:6379/0
ARTIFACT_ROOT=/tmp/storage

# Kaggle creds for the runner container
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_key
```

---

## 10) API Contract

### `GET /run`
**Query params:**
- `url` (required): Kaggle competition URL
- `callbackUrl` (optional): webhook to POST completion payload

**Response:**
```json
{
  "job_id": "b1e4...",
  "status_url": "http://localhost:8000/status/b1e4...",
  "artifact_base": "http://localhost:8000/artifacts/b1e4.../"
}
```

### `GET /status/{job_id}`
```json
{
  "job_id": "b1e4...",
  "status": "queued|running|done|failed",
  "submitted_at": "...",
  "started_at": "...",
  "ended_at": "...",
  "artifacts": {
    "submission": "/artifacts/<job_id>/submission.csv",
    "logs": "/artifacts/<job_id>/logs.txt",
    "report": "/artifacts/<job_id>/report.json"
  },
  "error": null
}
```

---

## 11) Disclaimer

This baseline targets typical tabular Kaggle competitions with `train.csv`, `test.csv`, and `sample_submission.csv`. Extension hooks are provided to support NLP and CV. Use at your own risk for arbitrary competitions.

