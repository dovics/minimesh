# RDMA multi-node deployment (placeholder)

The L3 tier depends on a real GPU cluster: GPU Operator + Multus + SR-IOV / RDMA shared device plugin + NCCL over RDMA (RoCE/IB).

This tier never blocks the tutorial's main line (L1/L2 already cover all parallel logic and single-node multi-GPU verification). It will be fleshed out in the "3D combination & multi-node K8s" chapter, delivering:

1. RDMA network prep: RoCE/IB NICs, switch configuration, IPoIB/RoCE parameters;
2. K8s components: NVIDIA GPU Operator (with the RDMA shared device plugin), Multus CNI, SR-IOV Device Plugin;
3. NetworkAttachmentDefinition and the RDMA annotations for training pods;
4. an nccl-tests container verification checklist: `all_reduce_perf` bandwidth baselines and cross-node busbw pass criteria;
5. common pitfalls: NCCL NIC selection (`NCCL_IB_HCA`/`NCCL_SOCKET_IFNAME`), PFC/ECN configuration, GPUDirect RDMA.

Until then, multi-node concurrency **code and tutorial logic** are already covered by L1 (gloo): multi-pod torchrun running inside a kind cluster counts as the container-orchestration-layer verification of the same code path.
