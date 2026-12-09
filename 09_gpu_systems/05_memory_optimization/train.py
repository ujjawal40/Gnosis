"""
Memory Optimization Experiments
===============================
Benchmarks gradient checkpointing and memory optimization techniques
on Fashion-MNIST using a configurable Transformer model.

Measures peak memory, training time, and accuracy with/without checkpointing.
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.checkpoint import checkpoint

try:
    from torchvision import datasets, transforms
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False


def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("Using CPU (memory tracking uses process RSS instead of CUDA memory)")
    return dev


def get_memory_mb(device):
    """Get current peak memory in MB."""
    if device.type == "cuda":
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated(device) / 1024 / 1024
    else:
        import os
        # Fallback: RSS from /proc on Linux
        try:
            with open(f"/proc/{os.getpid()}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024  # KB -> MB
        except Exception:
            return 0.0


def reset_memory_stats(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Configurable Transformer model
# ---------------------------------------------------------------------------
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        h = self.norm1(x)
        h, _ = self.attn(h, h, h, need_weights=False)
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x


class ConfigurableTransformer(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, seq_len, n_classes,
                 use_checkpointing=False):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        self.embed = nn.Linear(1, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        d_ff = d_model * 4
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_classes),
        )

    def forward(self, x):
        # x: (B, seq_len) -> (B, seq_len, 1)
        x = x.unsqueeze(-1)
        x = self.embed(x) + self.pos

        for block in self.blocks:
            if self.use_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        # Global average pool -> classify
        x = x.mean(dim=1)
        return self.head(x)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_fashion_mnist(batch_size=128):
    if HAS_TORCHVISION:
        transform = transforms.Compose([transforms.ToTensor()])
        train_ds = datasets.FashionMNIST("./data", train=True, download=True,
                                         transform=transform)
        test_ds = datasets.FashionMNIST("./data", train=False, download=True,
                                        transform=transform)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=batch_size)
    else:
        print("torchvision not available — using synthetic data")
        X_train = torch.randn(2000, 1, 28, 28)
        y_train = torch.randint(0, 10, (2000,))
        X_test = torch.randn(500, 1, 28, 28)
        y_test = torch.randint(0, 10, (500,))
        train_loader = DataLoader(TensorDataset(X_train, y_train),
                                  batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(TensorDataset(X_test, y_test),
                                 batch_size=batch_size)
    return train_loader, test_loader


def flatten_batch(images):
    """Flatten 28x28 images to a 784-length sequence of pixel values."""
    return images.view(images.size(0), -1)  # (B, 784)


# ---------------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        x = flatten_batch(images).to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for images, labels in loader:
        x = flatten_batch(images).to(device)
        labels = labels.to(device)
        logits = model(x)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return correct / total


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def param_memory_mb(model):
    """Memory for parameters in MB (float32)."""
    return count_parameters(model) * 4 / 1024 / 1024


def optimizer_memory_mb(model):
    """Estimated Adam optimizer memory: 2 extra copies of params (m and v)."""
    return count_parameters(model) * 4 * 2 / 1024 / 1024


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def run_experiment(n_layers, d_model, n_heads, use_ckpt, device,
                   train_loader, test_loader, epochs=3):
    """Train a model and return metrics, or None if OOM."""
    seq_len = 784  # 28*28 flattened Fashion-MNIST
    model = ConfigurableTransformer(
        n_layers=n_layers, d_model=d_model, n_heads=n_heads,
        seq_len=seq_len, n_classes=10, use_checkpointing=use_ckpt
    ).to(device)

    p_mem = param_memory_mb(model)
    o_mem = optimizer_memory_mb(model)
    n_params = count_parameters(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    reset_memory_stats(device)
    try:
        t0 = time.time()
        for ep in range(epochs):
            loss, acc = train_one_epoch(model, train_loader, optimizer,
                                        criterion, device)
        elapsed = (time.time() - t0) / epochs
        peak = get_memory_mb(device)
        test_acc = evaluate(model, test_loader, device)
        activation_mem = max(0.0, peak - p_mem - o_mem)
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return None
        raise

    return {
        "n_layers": n_layers,
        "d_model": d_model,
        "ckpt": use_ckpt,
        "n_params": n_params,
        "param_mb": p_mem,
        "optim_mb": o_mem,
        "act_mb": activation_mem,
        "peak_mb": peak,
        "sec_per_epoch": elapsed,
        "test_acc": test_acc,
    }


def main():
    print("=" * 70)
    print("MEMORY OPTIMIZATION EXPERIMENTS")
    print("Gradient checkpointing on Fashion-MNIST with Transformer")
    print("=" * 70)

    device = get_device()
    train_loader, test_loader = load_fashion_mnist(batch_size=64)

    # --- Experiment 1: Fixed model, with vs without checkpointing ----------
    print("\n--- Experiment 1: Checkpointing ON vs OFF (4 layers, d=256) ---\n")
    configs = [
        (4, 256, 4, False),
        (4, 256, 4, True),
    ]
    results = []
    for n_layers, d_model, n_heads, use_ckpt in configs:
        tag = "CKPT" if use_ckpt else "STD "
        print(f"  Training {tag}: {n_layers}L, d={d_model} ...", end=" ", flush=True)
        r = run_experiment(n_layers, d_model, n_heads, use_ckpt, device,
                           train_loader, test_loader, epochs=2)
        if r is None:
            print("OOM!")
        else:
            print(f"peak={r['peak_mb']:.1f} MB, acc={r['test_acc']:.3f}, "
                  f"time={r['sec_per_epoch']:.1f}s/epoch")
            results.append(r)

    # --- Experiment 2: Scaling model size ----------------------------------
    print("\n--- Experiment 2: Scaling model depth (d=256) ---\n")
    for n_layers in [2, 4, 6, 8]:
        for use_ckpt in [False, True]:
            tag = "CKPT" if use_ckpt else "STD "
            print(f"  {tag} {n_layers}L ...", end=" ", flush=True)
            r = run_experiment(n_layers, 256, 4, use_ckpt, device,
                               train_loader, test_loader, epochs=2)
            if r is None:
                print("OOM!")
                results.append({
                    "n_layers": n_layers, "d_model": 256, "ckpt": use_ckpt,
                    "n_params": 0, "param_mb": 0, "optim_mb": 0,
                    "act_mb": 0, "peak_mb": float("inf"),
                    "sec_per_epoch": 0, "test_acc": 0,
                })
            else:
                print(f"peak={r['peak_mb']:.1f} MB, acc={r['test_acc']:.3f}")
                results.append(r)

    # --- Memory breakdown --------------------------------------------------
    print("\n--- Memory Breakdown ---\n")
    print(f"{'Config':<22} {'Params':>8} {'ParamMB':>8} {'OptimMB':>8} "
          f"{'ActMB':>8} {'PeakMB':>8}")
    print("-" * 76)
    for r in results:
        if r["peak_mb"] == float("inf"):
            continue
        tag = "ckpt" if r["ckpt"] else "std"
        cfg = f"{r['n_layers']}L d={r['d_model']} {tag}"
        print(f"{cfg:<22} {r['n_params']:>8,} {r['param_mb']:>8.1f} "
              f"{r['optim_mb']:>8.1f} {r['act_mb']:>8.1f} {r['peak_mb']:>8.1f}")

    # --- Summary table -----------------------------------------------------
    print("\n--- Summary Table ---\n")
    print(f"{'Config':<22} {'PeakMB':>8} {'s/epoch':>8} {'Accuracy':>8}")
    print("-" * 50)
    for r in results:
        tag = "ckpt" if r["ckpt"] else "std"
        cfg = f"{r['n_layers']}L d={r['d_model']} {tag}"
        if r["peak_mb"] == float("inf"):
            print(f"{cfg:<22} {'OOM':>8} {'---':>8} {'---':>8}")
        else:
            print(f"{cfg:<22} {r['peak_mb']:>8.1f} "
                  f"{r['sec_per_epoch']:>8.1f} {r['test_acc']:>8.3f}")

    print("\n--- Key Takeaways ---")
    valid = [r for r in results if r["peak_mb"] != float("inf")]
    if len(valid) >= 2:
        std = [r for r in valid if not r["ckpt"]]
        ckpt = [r for r in valid if r["ckpt"]]
        if std and ckpt:
            s, c = std[0], ckpt[0]
            if s["peak_mb"] > 0:
                saving = (1 - c["peak_mb"] / s["peak_mb"]) * 100
                overhead = (c["sec_per_epoch"] / max(s["sec_per_epoch"], 1e-9)
                            - 1) * 100
                print(f"  Memory saving with checkpointing: {saving:.1f}%")
                print(f"  Time overhead from recomputation: {overhead:.1f}%")
    print("  Checkpointing trades ~33% extra compute for O(sqrt(L)) "
          "activation memory")
    print("  At scale, this is the difference between OOM and training.\n")


if __name__ == "__main__":
    main()
