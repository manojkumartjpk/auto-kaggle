FROM python:3.11-slim

# Install system packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    unzip \
 && rm -rf /var/lib/apt/lists/*
 
WORKDIR /opt/runner

COPY runner/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create non-root user
RUN useradd -ms /bin/bash runner
USER runner

COPY --chown=runner:runner runner /opt/runner

ENV PYTHONUNBUFFERED=1

CMD ["python", "pipeline.py"]
