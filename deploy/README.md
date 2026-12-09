# deploy/ — container images & cluster orchestration

Image builds + local cluster + multi-pod orchestration: the tutorial's entire runtime environment lives here.

## Layout

| Path | Purpose |
|------|------|
| `images/Dockerfile.cpu` | CPU image: python slim + CPU torch, torchrun entrypoint + gloo environment presets (tutorial main line) |
| `images/Dockerfile.cuda` | CUDA image: official pytorch runtime + NCCL presets (L2, pending GPU verification) |
| `kind/kind-config.yaml` | kind multi-node cluster (1 control-plane + 2 workers); `kind-up.sh` / `kind-down.sh` create/delete it in one command |
| `torchrun/headless-service.yaml` | headless service: pod DNS resolves directly to pod IPs (required by rendezvous) |
| `torchrun/statefulset.yaml` | bare torchrun multi-pod: StatefulSet + c10d rendezvous, zero operators (tutorial main line) |
| `torchrun/hello_distributed.py` | communication check script (allreduce/allgather), the StatefulSet's launch payload |

## How multi-pod networking works

The tutorial's main line orchestrates torchrun with **plain K8s objects**, no training operator:

1. StatefulSet gives every pod a stable name and DNS (`<pod>.<service>.<ns>.svc.cluster.local`);
2. every pod's torchrun joins the rendezvous at pod 0 via `--rdzv-backend=c10d --rdzv-endpoint=<pod-0 DNS>:29500`, forming one distributed job;
3. networking details (rendezvous, headless service, pod DNS) are fully explicit — exactly what this tutorial teaches;
4. operator-style solutions (e.g. Kubeflow Training Operator's PyTorchJob) are essentially wrappers that "compute master-addr/port for you, pull pods, wire up torchrun", hiding these details — so we don't use them; their job-level failure recovery / elastic scheduling is discussed separately in the elasticity chapter.

## Quick run

```bash
# Build and import the image
docker build -f deploy/images/Dockerfile.cpu -t minimesh:cpu .
kind create cluster --config deploy/kind/kind-config.yaml      # cluster name: minimesh-dev
kind load docker-image minimesh:cpu --name minimesh-dev
kubectl create namespace minimesh

# Launch the multi-pod torchrun job
kubectl apply -f deploy/torchrun/headless-service.yaml
kubectl apply -f deploy/torchrun/statefulset.yaml
kubectl -n minimesh logs hello-plain-0 -c pytorch | grep '^\[hello\]'
# Each of the three pods prints its rank and allreduce result, then exits
# (the StatefulSet restarting completed containers is expected)
```
