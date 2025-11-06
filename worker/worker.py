import os
import json
import time
import datetime as dt
import docker
import requests
from common.config import ARTIFACT_ROOT

RUNNER_IMAGE = os.getenv("RUNNER_IMAGE", "kaggle-runner:latest")

def process_job(job_id: str, url: str, callbackUrl: str | None):
    base = os.path.join(ARTIFACT_ROOT, job_id)
    os.makedirs(base, exist_ok=True)
    meta_path = os.path.join(base, "meta.json")

    def write_meta(update: dict):
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
        meta.update(update)
        with open(meta_path, "w") as f:
            json.dump(meta, f)

    # mark running
    open(os.path.join(base, "RUNNING"), "w").close()
    write_meta({"started_at": dt.datetime.utcnow().isoformat() + "Z", "status": "running"})

    # Launch runner container
    client = docker.from_env()
    env = {
        "JOB_ID": job_id,
        "KAGGLE_COMP_URL": url,
        "KAGGLE_USERNAME": os.getenv("KAGGLE_USERNAME", ""),
        "KAGGLE_KEY": os.getenv("KAGGLE_KEY", ""),
    }
    host_storage = "/tmp/storage"

    binds = {
        base: {"bind": "/job", "mode": "rw"},
        host_storage: {"bind": "/job/storage", "mode": "rw"},
    }
    try:
        container = client.containers.run(
            RUNNER_IMAGE,
            detach=True,
            environment=env,
            volumes=binds,
            network_mode="bridge",  # allow kaggle downloads; tighten in prod
            mem_limit=os.getenv("RUNNER_MEM_LIMIT", "4g"),
            nano_cpus=int(float(os.getenv("RUNNER_CPUS", "2")) * 1e9),
            user="1000:1000",
            working_dir="/opt/runner",
        )
        # stream logs
        logs_path = os.path.join(base, "logs.txt")
        with open(logs_path, "wb") as lf:
            for line in container.logs(stream=True, follow=True):
                lf.write(line)
        exit_code = container.wait().get("StatusCode", 1)
        container.remove()
        if exit_code == 0 and os.path.exists(os.path.join(base, "submission.csv")):
            # success
            open(os.path.join(base, "SUCCESS"), "w").close()
            write_meta({"ended_at": dt.datetime.utcnow().isoformat() + "Z", "status": "done"})
            if callbackUrl:
                try:
                    requests.post(callbackUrl, json={
                        "job_id": job_id,
                        "status": "done",
                        "artifacts": {
                            "submission": f"/artifacts/{job_id}/submission.csv",
                            "logs": f"/artifacts/{job_id}/logs.txt",
                            "report": f"/artifacts/{job_id}/report.json"
                        }
                    }, timeout=5)
                except Exception:
                    pass
        else:
            open(os.path.join(base, "FAILED"), "w").close()
            write_meta({"ended_at": dt.datetime.utcnow().isoformat() + "Z", "status": "failed",
                        "error": f"Runner exited with code {exit_code}"})
            if callbackUrl:
                try:
                    requests.post(callbackUrl, json={
                        "job_id": job_id,
                        "status": "failed"
                    }, timeout=5)
                except Exception:
                    pass
    except Exception as e:
        open(os.path.join(base, "FAILED"), "w").close()
        write_meta({"ended_at": dt.datetime.utcnow().isoformat() + "Z", "status": "failed", "error": str(e)})
        if callbackUrl:
            try:
                requests.post(callbackUrl, json={"job_id": job_id, "status": "failed"}, timeout=5)
            except Exception:
                pass
