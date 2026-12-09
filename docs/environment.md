# Environment setup, step by step

Goal: from a clean Linux dev machine to "local torchrun multi-process gloo" + "multi-pod gloo torchrun inside a kind cluster". The verification machine used throughout (Arch Linux, 24 cores, 30GB RAM, no GPU) is only an example — swap in your distro's package manager as needed.

## 0. Prerequisites

```bash
# Arch
sudo pacman -S docker kubectl git python
# uv (recommended; python -m venv + pip works too)
curl -LsSf https://astral.sh/uv/install.sh | sh
# kind
go install sigs.k8s.io/kind@latest     # or grab a release binary
```

Check versions: `docker info`, `kind version`, `kubectl version --client`. Add your user to the docker group (`sudo usermod -aG docker $USER`, re-login to apply).

## 1. Python environment (CPU-only torch)

```bash
cd minimesh
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt        # CPU-only torch, ~200MB
python -c "import torch; print(torch.__version__)"
```

## 2. L1: local torchrun multi-process gloo

```bash
torchrun --nproc-per-node=4 deploy/torchrun/hello_distributed.py --backend gloo
```

Expected: each process prints rank/local_rank/world_size, `allreduce_sum=6` (4 ranks, 0+1+2+3), final line ends with `— OK`. If so, local torchrun + gloo are working.

**Common pitfalls (local)**

- Port conflicts: torchrun's default rendezvous port is 29400; if taken, add `--rdzv-endpoint=localhost:29511` (or any free port).
- Without `OMP_NUM_THREADS`, torch warns and may over-subscribe threads; the scripts/images preset `OMP_NUM_THREADS=1`.

## 3. kind cluster (multi-node topology)

```bash
kind create cluster --config deploy/kind/kind-config.yaml    # cluster name: minimesh-dev
kubectl get nodes                                    # 1 control-plane + 2 workers, all Ready
```

`deploy/kind/kind-config.yaml` defines 1 control-plane + 2 workers to emulate multi-machine scheduling. Short on RAM? Delete the worker section.

> If your machine already hosts other kind clusters / kubeconfig contexts, this tutorial's cluster name always carries the `minimesh-` prefix to avoid confusion; switch with `kubectl config use-context kind-minimesh-dev`.

## 4. Multi-pod torchrun in the cluster: bare torchrun (tutorial main line)

How it works: StatefulSet gives every pod stable DNS (`<pod>.<service>.<ns>.svc.cluster.local`); all pods rendezvous at pod 0 via c10d. Manifests in `deploy/torchrun/`:

```bash
kubectl apply -f deploy/torchrun/headless-service.yaml
kubectl apply -f deploy/torchrun/statefulset.yaml
kubectl -n minimesh logs hello-plain-0 -c pytorch   # each rank prints its allreduce result
```

Each rank prints its rank and `allreduce_sum=3` (3 pods, 0+1+2), then `— OK`.

Why plain K8s objects instead of a training operator: operator-style solutions are essentially wrappers that "compute master-addr/port for you, pull pods, wire up torchrun", hiding the networking details — and rendezvous, headless service, and pod DNS are exactly what this tutorial teaches. StatefulSet is built for long-running services rather than batch jobs — containers that exit get restarted (the `RESTARTS` counter climbs); that limitation is addressed in the elasticity/fault-recovery chapter, where job-level orchestration is introduced.

Other cluster orchestration options (recorded here only; the tutorial does not expand on them): Kubeflow Training Operator / PyTorchJob (computes master-addr/port for you, adds job-level recovery), MPI Operator (HPC/MPI ecosystem inertia), Volcano (batch scheduler), Kueue + JobSet (the newer K8s-native option), Ray Train (different programming model, not torchrun-based).

## 5. How in-cluster torchrun works, and common pitfalls

Networking principle of in-cluster torchrun:

- **Bare torchrun (main line)**: StatefulSet pod DNS is stable by construction (`hello-plain-0.hello-plain...`); all ranks meet via `--rdzv-backend=c10d --rdzv-endpoint=<pod-0 DNS>:29500`, keeping the networking fully explicit.

This networking model (StatefulSet stable DNS + c10d rendezvous) is the foundation for all later K8s distributed training.

**Common pitfalls**

- **rdzv port**: torchrun's default rendezvous port is 29400; change `--rdzv-endpoint` if the port is taken or blocked by a NetworkPolicy; with static bootstrap (`--master-addr/--master-port`) change `--master-port` instead.
- **Static rendezvous hangs inside containers (local docker run)**: the default entrypoint (static mode) can hang indefinitely under some container networks, related to container-hostname DNS resolution (more likely with virtual NICs / VPNs on the host); passing `--rdzv-backend=c10d --rdzv-endpoint=localhost:29400` explicitly is more robust. K8s pod networking is unaffected.
- **DNS resolution failures**: headless-service pod DNS requires service and pod names to match (`hello-plain-0`, etc.). Verify: `kubectl run -it --rm dnscheck --image=busybox --restart=Never -- nslookup hello-plain-0.hello-plain.minimesh.svc.cluster.local`.
- **Image pull failures**: kind clusters pull from the local containerd — you must `kind load docker-image` first; if pods sit in `ImagePullBackOff`, check the tag matches the manifest (see 6.1). If `kind load` reports `content digest ... not found` (a known issue with multi-arch image exports), fall back to `docker save -o x.tar` + `docker exec -i <node> ctr -n k8s.io images import - < x.tar`, then delete the pod to force re-creation (a kind node's `/tmp` is tmpfs — `docker cp` in is lost, so you must pipe through stdin).
- **CPU affinity**: other containers share the dev machine's CPUs; set `OMP_NUM_THREADS=1` for torchrun multi-process runs to avoid thread over-subscription.

## 6. Building and loading the two images

### 6.1 CPU image (tutorial main line)

```bash
docker build -f deploy/images/Dockerfile.cpu -t minimesh:cpu .
kind load docker-image minimesh:cpu --name minimesh-dev
```

> **Base image version**: both Dockerfiles expose a `BASE_IMAGE` build-arg to pin a Docker Hub version, e.g. `--build-arg BASE_IMAGE=python:3.12-slim`.
> **After code changes**: prefer a new tag (e.g. `cpu-cv2`) with a fresh build + load + manifest update, to avoid containerd serving stale layers under the same tag; the tutorial manifests use `minimesh:cpu` throughout.

### 6.2 CUDA image (L2 tier; ships a verification checklist without GPUs)

```bash
docker build -f deploy/images/Dockerfile.cuda -t minimesh:cuda .
```

- Based on `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` (bundles NCCL 2.x); the training code is identical to the CPU image, only `--backend nccl`.
- **No NVIDIA GPU on the verification machine, so this tier ships the image + verification checklist (Appendix B), marked as pending GPU verification.**

## Appendix A: getting-started acceptance checklist (matches the current deliverable)

- [x] Repo skeleton complete; README explains the three-tier strategy and quick start
- [x] Local gloo torchrun hello-world (4 processes) passes (`deploy/torchrun/hello_distributed.py`; expected output in deploy/README.md)
- [x] Multi-pod gloo torchrun in a kind cluster: bare-torchrun manifests verified live (section 4)
- [x] CUDA/CPU dual-image build documented (`deploy/images/` + section 6)
- [ ] Push to GitHub (pending repo-name confirmation + credentials)

## Appendix B: L2 (single-node multi-GPU NCCL) verification checklist — pending GPU

Run on a machine with NVIDIA GPUs; all green means L2 is verified:

1. `nvidia-smi` shows all cards; driver ≥ 550 (matches CUDA 12.4).
2. `docker run --rm --gpus all minimesh:cuda torchrun --nproc-per-node=<#GPUs> deploy/torchrun/hello_distributed.py --backend nccl` → each rank prints `device=cuda:<n>`, allreduce correct, ends with `— OK`.
3. (Optional) `nccl-tests` allreduce bandwidth sanity check: `docker run --rm --gpus all --shm-size=8g <nccl-tests image>`; `busbw` shows no anomalously low values.
4. K8s (optional): install the NVIDIA GPU Operator or nvidia device plugin on GPU nodes, request `resources.limits: nvidia.com/gpu: 1` in the pod, and confirm `nvidia-smi` works inside the pod.
