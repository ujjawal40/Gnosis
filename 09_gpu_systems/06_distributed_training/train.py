"""
Distributed Training Simulation Experiments
============================================
Simulates multi-GPU data parallelism, FSDP memory analysis, AllReduce
communication costs, and pipeline parallelism bubble overhead — all on a
single device so the experiments run anywhere.

Key experiments:
1. Data-parallel gradient averaging (verify equivalence to large-batch SGD)
2. DDP vs FSDP Stage 1/2/3 memory comparison
3. AllReduce communication volume scaling
4. Pipeline parallelism bubble fraction analysis
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms


def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("Using CPU (all experiments are single-device simulations)")
    return dev


# ---------------------------------------------------------------------------
# Simple model used across experiments
# ---------------------------------------------------------------------------
class SimpleMLP(nn.Module):
    def __init__(self, input_dim=784, hidden=256, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ---------------------------------------------------------------------------
# Experiment 1: Data-Parallel Gradient Averaging
# ---------------------------------------------------------------------------
def experiment_data_parallel(device):
    """Simulate splitting a batch across N 'GPUs', averaging gradients,
    and show it equals single-device training on the full batch."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 1: Data-Parallel Gradient Averaging Simulation")
    print("=" * 70)

    transform = transforms.Compose([transforms.ToTensor(),
                                     transforms.Normalize((0.5,), (0.5,))])
    dataset = torchvision.datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=transform)
    subset = Subset(dataset, range(256))
    loader = DataLoader(subset, batch_size=256, shuffle=False)
    images, labels = next(iter(loader))
    images, labels = images.to(device), labels.to(device)

    torch.manual_seed(42)
    ref_model = SimpleMLP().to(device)

    for num_gpus in [1, 2, 4, 8]:
        torch.manual_seed(42)
        model = SimpleMLP().to(device)

        chunks_x = images.chunk(num_gpus)
        chunks_y = labels.chunk(num_gpus)

        # accumulate gradients from each "GPU"
        model.zero_grad()
        for cx, cy in zip(chunks_x, chunks_y):
            loss = F.cross_entropy(model(cx), cy)
            loss.backward()

        # average gradients (simulates AllReduce mean)
        for p in model.parameters():
            if p.grad is not None:
                p.grad.div_(num_gpus)

        grad_norm = sum(p.grad.norm().item() ** 2
                        for p in model.parameters() if p.grad is not None) ** 0.5

        # single-device reference
        ref_model.load_state_dict(model.state_dict())
        ref_model.zero_grad()
        ref_loss = F.cross_entropy(ref_model(images), labels)
        ref_loss.backward()
        ref_norm = sum(p.grad.norm().item() ** 2
                       for p in ref_model.parameters() if p.grad is not None) ** 0.5

        max_diff = max(
            (p1.grad - p2.grad).abs().max().item()
            for p1, p2 in zip(model.parameters(), ref_model.parameters())
            if p1.grad is not None)

        print(f"  GPUs={num_gpus:2d}  |  grad_norm={grad_norm:.6f}  "
              f"ref_norm={ref_norm:.6f}  max_diff={max_diff:.2e}")

    print("  => Averaged gradients match single-device large-batch gradients.")


# ---------------------------------------------------------------------------
# Experiment 2: DDP vs FSDP Memory Estimates
# ---------------------------------------------------------------------------
def experiment_memory_comparison():
    """Calculate per-GPU memory for DDP and FSDP stages 1-3."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 2: DDP vs FSDP Memory per GPU")
    print("=" * 70)
    print("  Assumes: FP32 params (4B each), Adam optimizer (8B state/param)")
    print("  Memory = params + gradients + optimizer_state\n")

    param_counts = {"10M": 10e6, "100M": 100e6, "1B": 1e9}
    world_sizes = [1, 2, 4, 8]

    header = f"  {'Model':>6s} | {'GPUs':>4s} | {'DDP (GB)':>9s} | {'FSDP-1':>8s} | {'FSDP-2':>8s} | {'FSDP-3':>8s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for name, P in param_counts.items():
        for N in world_sizes:
            bytes_per_param = 4
            param_mem = P * bytes_per_param
            grad_mem = P * bytes_per_param
            # Adam: momentum (4B) + variance (4B) = 8B per param
            opt_mem = P * 8

            # DDP: full copy on every GPU
            ddp = (param_mem + grad_mem + opt_mem) / 1e9

            # FSDP Stage 1: shard optimizer only
            fsdp1 = (param_mem + grad_mem + opt_mem / N) / 1e9

            # FSDP Stage 2: shard optimizer + gradients
            fsdp2 = (param_mem + grad_mem / N + opt_mem / N) / 1e9

            # FSDP Stage 3: shard everything
            fsdp3 = (param_mem / N + grad_mem / N + opt_mem / N) / 1e9

            print(f"  {name:>6s} | {N:>4d} | {ddp:>8.2f}G | {fsdp1:>7.2f}G | {fsdp2:>7.2f}G | {fsdp3:>7.2f}G")


# ---------------------------------------------------------------------------
# Experiment 3: AllReduce Communication Volume
# ---------------------------------------------------------------------------
def experiment_allreduce_comm():
    """Calculate AllReduce bytes using the ring algorithm."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 3: Ring AllReduce Communication Volume")
    print("=" * 70)
    print("  Ring AllReduce: each GPU sends 2*(N-1)/N of its data total")
    print("  (reduce-scatter + all-gather phases)\n")

    param_counts = {"10M": 10e6, "100M": 100e6, "1B": 1e9}
    world_sizes = [2, 4, 8, 16, 32, 64]

    header = f"  {'Model':>6s} | " + " | ".join(f"N={n:>2d}" for n in world_sizes)
    print(header)
    print("  " + "-" * (len(header) - 2))

    for name, P in param_counts.items():
        # total bytes sent per GPU = 2 * (N-1)/N * param_size
        param_bytes = P * 4  # FP32
        volumes = []
        for N in world_sizes:
            vol_gb = 2 * (N - 1) / N * param_bytes / 1e9
            volumes.append(f"{vol_gb:>5.1f}GB")
        print(f"  {name:>6s} | " + " | ".join(volumes))

    print("\n  Observation: per-GPU comm approaches 2x param size as N grows.")
    print("  Bandwidth-optimal: ring AllReduce saturates the bisection bandwidth.")


# ---------------------------------------------------------------------------
# Experiment 4: Pipeline Parallelism Bubble Analysis
# ---------------------------------------------------------------------------
def experiment_pipeline_bubble():
    """Analyze pipeline bubble fraction with varying micro-batches and stages."""
    print("\n" + "=" * 70)
    print("EXPERIMENT 4: Pipeline Parallelism Bubble Fraction")
    print("=" * 70)
    print("  GPipe schedule: bubble = (stages - 1) / (microbatches + stages - 1)")
    print("  Lower is better — means more time spent on useful computation.\n")

    stages_list = [2, 4, 8]
    microbatch_counts = [1, 2, 4, 8, 16, 32, 64]

    header = f"  {'Stages':>6s} | " + " | ".join(f"m={m:>2d}" for m in microbatch_counts)
    print(header)
    print("  " + "-" * (len(header) - 2))

    for S in stages_list:
        fracs = []
        for M in microbatch_counts:
            bubble = (S - 1) / (M + S - 1)
            fracs.append(f"{bubble:>5.1%}")
        print(f"  S={S:>4d} | " + " | ".join(fracs))

    print("\n  Rule of thumb: set microbatches >= 4x stages to keep bubble < 20%.")

    # Throughput simulation: time units per micro-batch = 1 (fwd) + 1 (bwd)
    print("\n  Throughput comparison (relative to ideal):")
    print(f"  {'Stages':>6s} | {'Micro':>5s} | {'Ideal':>7s} | {'Actual':>7s} | {'Efficiency':>10s}")
    print("  " + "-" * 50)
    for S in stages_list:
        for M in [4, 16, 64]:
            ideal_time = 2 * M  # M micro-batches x (fwd + bwd)
            # GPipe total time: 2*M + 2*(S-1) warmup/cooldown
            actual_time = 2 * M + 2 * (S - 1)
            eff = ideal_time / actual_time
            print(f"  S={S:>4d} | M={M:>3d} | {ideal_time:>6d}t | {actual_time:>6d}t | {eff:>9.1%}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Distributed Training Simulation Experiments")
    print("=" * 70)
    print("All experiments run on a single device — no multi-GPU required.")
    print("We simulate the communication patterns and memory footprints.\n")

    device = get_device()

    experiment_data_parallel(device)
    experiment_memory_comparison()
    experiment_allreduce_comm()
    experiment_pipeline_bubble()

    print("\n" + "=" * 70)
    print("KEY TAKEAWAYS")
    print("=" * 70)
    print("  1. Data parallelism: averaged gradients = large-batch gradients exactly")
    print("  2. FSDP Stage 3 reduces per-GPU memory by ~Nx (N = world size)")
    print("  3. Ring AllReduce comm per GPU is ~2x param size regardless of N")
    print("  4. Pipeline parallelism needs many micro-batches to reduce bubble")
    print("=" * 70)


if __name__ == "__main__":
    main()
