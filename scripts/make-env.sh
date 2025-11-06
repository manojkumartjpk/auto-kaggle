#!/usr/bin/env bash
set -euo pipefail
mkdir -p .infra
if [ ! -f .infra/.env ]; then
  cp .infra/.env.example .infra/.env
  echo ".infra/.env created. Fill in KAGGLE_USERNAME and KAGGLE_KEY."
else
  echo ".infra/.env already exists."
fi
