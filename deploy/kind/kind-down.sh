#!/usr/bin/env bash
# Delete the minimesh-dev kind cluster.
set -euo pipefail
kind delete cluster --name minimesh-dev
