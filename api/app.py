import os
import uuid
import datetime as dt
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, AnyHttpUrl
from redis import Redis
from rq import Queue
from rq.job import Retry
from typing import Optional

from common.config import REDIS_URL, ARTIFACT_ROOT

app = FastAPI(title="Kaggle Auto-Submission Agent")

redis_conn = Redis.from_url(REDIS_URL)
queue = Queue("kaggle-jobs", connection=redis_conn)

# Serve artifacts directory
if not os.path.isdir(ARTIFACT_ROOT):
    os.makedirs(ARTIFACT_ROOT, exist_ok=True)

app.mount("/artifacts", StaticFiles(directory=ARTIFACT_ROOT), name="artifacts")

class RunResponse(BaseModel):
    job_id: str
    status_url: str
    artifact_base: str

def _artifact_paths(job_id: str):
    base = os.path.join(ARTIFACT_ROOT, job_id)
    return {
        "base": base,
        "submission": os.path.join(base, "submission.csv"),
        "logs": os.path.join(base, "logs.txt"),
        "report": os.path.join(base, "report.json"),
        "meta": os.path.join(base, "meta.json"),
    }

@app.get("/run", response_model=RunResponse)
def run(url: str = Query(..., description="Kaggle competition URL"),
        callbackUrl: Optional[str] = Query(None, description="Webhook to POST completion payload")):
    if not url.startswith("http"):
        raise HTTPException(400, "Invalid URL")
    job_id = uuid.uuid4().hex[:24]
    paths = _artifact_paths(job_id)
    os.makedirs(paths["base"], exist_ok=True)
    meta = {
        "job_id": job_id,
        "url": url,
        "callbackUrl": callbackUrl,
        "submitted_at": dt.datetime.utcnow().isoformat() + "Z",
        "status": "queued"
    }
    with open(paths["meta"], "w") as f:
        import json; json.dump(meta, f)

    # Enqueue job for the worker
    queue.enqueue("worker.process_job", job_id, url, callbackUrl, job_timeout=60*60*2, retry=Retry(max=3))

    host = os.getenv("PUBLIC_HOST", "http://localhost:8000")
    return RunResponse(
        job_id=job_id,
        status_url=f"{host}/status/{job_id}",
        artifact_base=f"{host}/artifacts/{job_id}/"
    )

@app.get("/status/{job_id}")
def status(job_id: str):
    paths = _artifact_paths(job_id)
    meta_path = paths["meta"]
    if not os.path.exists(meta_path):
        raise HTTPException(404, "Unknown job_id")

    import json
    with open(meta_path, "r") as f:
        meta = json.load(f)

    # derive state from artifacts if present
    if os.path.exists(paths["submission"]):
        meta["status"] = "done"
    elif os.path.exists(os.path.join(paths["base"], "FAILED")):
        meta["status"] = "failed"
    elif os.path.exists(os.path.join(paths["base"], "RUNNING")):
        meta["status"] = "running"
    else:
        meta["status"] = meta.get("status", "queued")

    artifacts = {}
    host = os.getenv("PUBLIC_HOST", "http://localhost:8000")
    base = f"{host}/artifacts/{job_id}"
    if os.path.exists(paths["submission"]):
        artifacts["submission"] = f"{base}/submission.csv"
    if os.path.exists(paths["logs"]):
        artifacts["logs"] = f"{base}/logs.txt"
    if os.path.exists(paths["report"]):
        artifacts["report"] = f"{base}/report.json"

    return JSONResponse({
        "job_id": job_id,
        "status": meta["status"],
        "submitted_at": meta.get("submitted_at"),
        "started_at": meta.get("started_at"),
        "ended_at": meta.get("ended_at"),
        "artifacts": artifacts,
        "error": meta.get("error")
    })
