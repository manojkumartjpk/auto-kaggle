import os

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
ARTIFACT_ROOT = os.getenv("ARTIFACT_ROOT", os.path.abspath(os.path.join(os.getcwd(), "storage")))
