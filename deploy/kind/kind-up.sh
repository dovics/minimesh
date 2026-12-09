#!/usr/bin/env bash
# Create the minimesh-dev kind cluster (multi-node topology) and import the tutorial image.
# Usage: ./kind-up.sh [CPU image tag, default minimesh:cpu]
set -euo pipefail
cd "$(dirname "$0")/../.." # repo root

IMAGE="${1:-minimesh:cpu}"

kind create cluster --config deploy/kind/kind-config.yaml
kind load docker-image "$IMAGE" --name minimesh-dev
echo "minimesh-dev ready, image $IMAGE imported. Next: kubectl apply -f deploy/torchrun/"
