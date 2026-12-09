"""
Distributed Training Concepts — PyTorch Simulations

Educational single-process simulations of multi-GPU training strategies:
DDP, FSDP, tensor parallelism, and pipeline parallelism.

No actual multi-process launching — all strategies are simulated on a
single device so the algorithms and memory trade-offs can be studied
without a multi-GPU cluster.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# DDP Simulator
# ---------------------------------------------------------------------------

class DDPSimulator:
    """Simulate DistributedDataParallel on a single device.

    Real DDP replicates the model on N GPUs, splits the batch, runs
    forward/backward independently, then AllReduces gradients so every
    replica sees the same averaged gradient before the optimizer step.

    Here we simulate N "virtual workers" by chunking the batch, computing
    gradients per chunk, and averaging them — mathematically identical to
    what DDP does across processes.
    """

    def __init__(self, model: nn.Module, num_workers: int = 4):
        self.model = model
        self.num_workers = num_workers
        self.device = next(model.parameters()).device

    def forward_backward(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        loss_fn: nn.Module,
    ) -> float:
        """Split batch across virtual workers, average gradients."""
        self.model.zero_grad()

        chunks_x = x.chunk(self.num_workers)
        chunks_y = y.chunk(self.num_workers)

        total_loss = 0.0
        accumulated_grads: Dict[str, torch.Tensor] = {}

        for worker_id, (cx, cy) in enumerate(zip(chunks_x, chunks_y)):
            self.model.zero_grad()
            out = self.model(cx)
            loss = loss_fn(out, cy)
            loss.backward()
            total_loss += loss.item() * cx.size(0)

            for name, p in self.model.named_parameters():
                if p.grad is not None:
                    if name not in accumulated_grads:
                        accumulated_grads[name] = p.grad.clone()
                    else:
                        accumulated_grads[name] += p.grad

        # AllReduce (average)
        for name, p in self.model.named_parameters():
            if name in accumulated_grads:
                p.grad = accumulated_grads[name] / self.num_workers

        return total_loss / x.size(0)

    def communication_volume(self) -> int:
        """Bytes sent per AllReduce (ring algorithm): 2*(N-1)/N * model_bytes."""
        model_bytes = sum(p.numel() * p.element_size() for p in self.model.parameters())
        factor = 2 * (self.num_workers - 1) / self.num_workers
        return int(model_bytes * factor)


# ---------------------------------------------------------------------------
# FSDP Simulator
# ---------------------------------------------------------------------------

class FSDPSimulator:
    """Simulate Fully Sharded Data Parallel (ZeRO Stage 3).

    In FSDP each worker holds only 1/N of the parameters. Before a layer's
    forward pass the full parameters are gathered (AllGather), used, then
    discarded. The same happens before backward. Gradients are reduce-
    scattered so each worker keeps only its shard of the gradient.

    We simulate this on a single device by explicitly sharding and
    gathering parameter tensors.
    """

    def __init__(self, model: nn.Module, num_workers: int = 4):
        self.model = model
        self.num_workers = num_workers
        self._shard_parameters()

    def _shard_parameters(self) -> None:
        """Replace each parameter with its 1/N shard (worker 0's portion)."""
        self.full_shapes: Dict[str, torch.Size] = {}
        self.shards: Dict[str, torch.Tensor] = {}
        for name, p in self.model.named_parameters():
            self.full_shapes[name] = p.shape
            flat = p.data.detach().flatten()
            shard_size = math.ceil(flat.numel() / self.num_workers)
            self.shards[name] = flat[:shard_size].clone()

    def _gather(self, name: str) -> torch.Tensor:
        """Simulate AllGather: replicate shard N times then trim."""
        shard = self.shards[name]
        full_numel = self.full_shapes[name].numel()
        gathered = shard.repeat(self.num_workers)[:full_numel]
        return gathered.reshape(self.full_shapes[name])

    def memory_per_worker(self) -> Dict[str, float]:
        """Estimate per-worker memory in MB for parameters + optimizer (Adam)."""
        total_params = sum(p.numel() for p in self.model.parameters())
        shard_params = total_params / self.num_workers
        bytes_per_param = 4  # float32

        param_mb = shard_params * bytes_per_param / 1e6
        # Adam: momentum + variance per param
        optim_mb = shard_params * bytes_per_param * 2 / 1e6
        grad_mb = shard_params * bytes_per_param / 1e6

        return {
            "parameters_MB": round(param_mb, 2),
            "optimizer_MB": round(optim_mb, 2),
            "gradients_MB": round(grad_mb, 2),
            "total_MB": round(param_mb + optim_mb + grad_mb, 2),
        }


# ---------------------------------------------------------------------------
# Tensor Parallelism (Megatron-style)
# ---------------------------------------------------------------------------

class ColumnParallelLinear(nn.Module):
    """Split weight columns across N virtual workers.

    Input X is replicated. Each worker computes X @ W_i where W_i is a
    column-shard of W. The partial outputs are concatenated (AllGather)
    to form the full output.
    """

    def __init__(self, in_features: int, out_features: int, num_workers: int = 2):
        super().__init__()
        assert out_features % num_workers == 0
        self.num_workers = num_workers
        self.shard_size = out_features // num_workers
        self.shards = nn.ModuleList([
            nn.Linear(in_features, self.shard_size, bias=(i == 0))
            for i in range(num_workers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [shard(x) for shard in self.shards]
        return torch.cat(parts, dim=-1)  # AllGather


class RowParallelLinear(nn.Module):
    """Split weight rows across N virtual workers.

    Input is split along the feature dimension. Each worker computes
    X_i @ W_i. Partial results are summed (AllReduce) to form the
    output — no concatenation needed.
    """

    def __init__(self, in_features: int, out_features: int, num_workers: int = 2):
        super().__init__()
        assert in_features % num_workers == 0
        self.num_workers = num_workers
        self.shard_size = in_features // num_workers
        self.shards = nn.ModuleList([
            nn.Linear(self.shard_size, out_features, bias=(i == 0))
            for i in range(num_workers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = x.split(self.shard_size, dim=-1)
        outputs = [shard(part) for shard, part in zip(self.shards, parts)]
        return sum(outputs)  # AllReduce


class TensorParallelMLP(nn.Module):
    """Two-layer MLP with Megatron-style tensor parallelism.

    Linear1 is column-parallel (split output features).
    Linear2 is row-parallel (split input features).
    This arrangement requires only one AllReduce between the two layers.
    """

    def __init__(self, d_model: int, d_ff: int, num_workers: int = 2):
        super().__init__()
        self.fc1 = ColumnParallelLinear(d_model, d_ff, num_workers)
        self.fc2 = RowParallelLinear(d_ff, d_model, num_workers)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.activation(self.fc1(x)))


# ---------------------------------------------------------------------------
# Pipeline Parallelism
# ---------------------------------------------------------------------------

class PipelineStage(nn.Module):
    """A single stage of a pipeline-parallel model.

    In pipeline parallelism the model is partitioned into sequential stages
    placed on different devices. Micro-batches flow through the pipeline
    so that multiple stages are active concurrently.
    """

    def __init__(self, layers: nn.Sequential, stage_id: int):
        super().__init__()
        self.layers = layers
        self.stage_id = stage_id

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class PipelineParallelSimulator:
    """Simulate GPipe-style micro-batch pipelining on one device.

    Splits the mini-batch into micro-batches and runs them through
    sequential stages, tracking the pipeline schedule.
    """

    def __init__(self, stages: List[PipelineStage], num_microbatches: int = 4):
        self.stages = stages
        self.num_microbatches = num_microbatches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        microbatches = x.chunk(self.num_microbatches)
        outputs = []
        for mb in microbatches:
            hidden = mb
            for stage in self.stages:
                hidden = stage(hidden)
            outputs.append(hidden)
        return torch.cat(outputs, dim=0)

    def bubble_fraction(self) -> float:
        """Fraction of time wasted in pipeline bubbles.

        With S stages and M micro-batches the bubble overhead is (S-1)/M.
        More micro-batches ⇒ less bubble, but also smaller per-micro-batch
        and more activation memory.
        """
        S = len(self.stages)
        M = self.num_microbatches
        return (S - 1) / (S - 1 + M)


# ---------------------------------------------------------------------------
# Memory Estimator
# ---------------------------------------------------------------------------

@dataclass
class MemoryEstimate:
    params_MB: float
    gradients_MB: float
    optimizer_MB: float
    activations_MB: float
    total_MB: float


class MemoryEstimator:
    """Estimate per-GPU memory for different distributed strategies.

    Assumptions: float32 parameters, Adam optimizer (2 states per param),
    activations proportional to batch_size * seq_len * d_model * num_layers.
    """

    def __init__(
        self,
        num_params: int,
        num_layers: int = 12,
        d_model: int = 768,
        seq_len: int = 512,
        batch_size: int = 32,
    ):
        self.num_params = num_params
        self.num_layers = num_layers
        self.d_model = d_model
        self.seq_len = seq_len
        self.batch_size = batch_size

    def _activation_mb(self, batch_size: int) -> float:
        # ~34 * hidden * seq_len * layers bytes per sample (transformer heuristic)
        bytes_est = 34 * self.d_model * self.seq_len * self.num_layers * batch_size
        return bytes_est / 1e6

    def estimate(
        self,
        strategy: str = "ddp",
        num_gpus: int = 1,
    ) -> MemoryEstimate:
        """Estimate memory per GPU.

        strategy: "none", "ddp", "fsdp_stage1", "fsdp_stage2", "fsdp_stage3"
        """
        B = 4  # bytes per float32
        P = self.num_params
        N = max(num_gpus, 1)
        per_gpu_batch = self.batch_size // N

        if strategy in ("none", "ddp"):
            params = P * B
            grads = P * B
            optim = P * B * 2  # Adam m + v
        elif strategy == "fsdp_stage1":
            params = P * B
            grads = P * B
            optim = (P * B * 2) / N
        elif strategy == "fsdp_stage2":
            params = P * B
            grads = (P * B) / N
            optim = (P * B * 2) / N
        elif strategy == "fsdp_stage3":
            params = (P * B) / N
            grads = (P * B) / N
            optim = (P * B * 2) / N
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        act = self._activation_mb(per_gpu_batch) * 1e6  # back to bytes

        return MemoryEstimate(
            params_MB=round(params / 1e6, 1),
            gradients_MB=round(grads / 1e6, 1),
            optimizer_MB=round(optim / 1e6, 1),
            activations_MB=round(act / 1e6, 1),
            total_MB=round((params + grads + optim + act) / 1e6, 1),
        )


# ---------------------------------------------------------------------------
# Communication Profiler
# ---------------------------------------------------------------------------

class CommunicationProfiler:
    """Estimate communication volume for different distributed strategies."""

    def __init__(self, num_params: int, num_gpus: int = 4):
        self.num_params = num_params
        self.num_gpus = num_gpus
        self.bytes_per_param = 4

    def ddp_allreduce(self) -> Dict[str, float]:
        """Ring AllReduce: 2*(N-1)/N * model_size per step."""
        model_bytes = self.num_params * self.bytes_per_param
        N = self.num_gpus
        volume = 2 * (N - 1) / N * model_bytes
        return {"algorithm": "Ring AllReduce", "volume_MB": round(volume / 1e6, 1)}

    def fsdp_allgather_reducescatter(self) -> Dict[str, float]:
        """FSDP: AllGather params before forward + ReduceScatter grads after backward."""
        model_bytes = self.num_params * self.bytes_per_param
        N = self.num_gpus
        allgather = (N - 1) / N * model_bytes  # forward
        reduce_scatter = (N - 1) / N * model_bytes  # backward
        total = allgather + reduce_scatter
        return {
            "algorithm": "AllGather + ReduceScatter",
            "allgather_MB": round(allgather / 1e6, 1),
            "reduce_scatter_MB": round(reduce_scatter / 1e6, 1),
            "total_MB": round(total / 1e6, 1),
        }

    def pipeline_p2p(self, microbatch_activation_bytes: int) -> Dict[str, float]:
        """Pipeline: point-to-point sends between adjacent stages per micro-batch."""
        total = microbatch_activation_bytes * (self.num_gpus - 1) * 2
        return {"algorithm": "P2P (pipeline)", "volume_MB": round(total / 1e6, 1)}

    def summary(self) -> None:
        print(f"\n{'='*55}")
        print(f"Communication Volume  |  {self.num_params/1e6:.0f}M params, {self.num_gpus} GPUs")
        print(f"{'='*55}")

        ddp = self.ddp_allreduce()
        fsdp = self.fsdp_allgather_reducescatter()
        print(f"  DDP  AllReduce      : {ddp['volume_MB']:>8.1f} MB / step")
        print(f"  FSDP AllGather      : {fsdp['allgather_MB']:>8.1f} MB / step")
        print(f"  FSDP ReduceScatter  : {fsdp['reduce_scatter_MB']:>8.1f} MB / step")
        print(f"  FSDP total          : {fsdp['total_MB']:>8.1f} MB / step")
        print(f"{'='*55}")


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def demo() -> None:
    device = get_device()
    print(f"Device: {device}\n")

    # --- DDP Simulation ---
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10))
    model.to(device)
    ddp = DDPSimulator(model, num_workers=4)
    x = torch.randn(32, 64, device=device)
    y = torch.randint(0, 10, (32,), device=device)
    loss = ddp.forward_backward(x, y, nn.CrossEntropyLoss())
    print(f"DDP Sim  |  loss={loss:.4f}  comm={ddp.communication_volume()/1e3:.1f} KB/step")

    # --- Tensor Parallel MLP ---
    tp_mlp = TensorParallelMLP(64, 256, num_workers=2).to(device)
    out = tp_mlp(torch.randn(4, 64, device=device))
    print(f"TP MLP   |  input=(4,64) → output={tuple(out.shape)}")

    # --- Pipeline Parallel ---
    stages = [
        PipelineStage(nn.Sequential(nn.Linear(64, 64), nn.ReLU()), stage_id=i)
        for i in range(4)
    ]
    for s in stages:
        s.to(device)
    pipe = PipelineParallelSimulator(stages, num_microbatches=8)
    out = pipe.forward(torch.randn(32, 64, device=device))
    print(f"Pipeline |  bubble fraction = {pipe.bubble_fraction():.2%}  (4 stages, 8 μ-batches)")

    # --- Memory Estimation (125M param model) ---
    est = MemoryEstimator(num_params=125_000_000, num_layers=12, d_model=768)
    print(f"\n{'Strategy':<18} {'Params':>8} {'Grads':>8} {'Optim':>8} {'Act':>8} {'Total':>8}")
    print("-" * 60)
    for strat in ["ddp", "fsdp_stage1", "fsdp_stage2", "fsdp_stage3"]:
        m = est.estimate(strat, num_gpus=4)
        print(f"{strat:<18} {m.params_MB:>7.0f}  {m.gradients_MB:>7.0f}  "
              f"{m.optimizer_MB:>7.0f}  {m.activations_MB:>7.0f}  {m.total_MB:>7.0f}")

    # --- Communication ---
    CommunicationProfiler(125_000_000, num_gpus=4).summary()


if __name__ == "__main__":
    demo()
