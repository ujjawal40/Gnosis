"""
Mixed Precision Training Experiments
=====================================

Compare training a CNN on Fashion-MNIST under different numerical precisions:
  - FP32 (baseline)
  - FP16 with manual loss scaling
  - AMP (torch.cuda.amp autocast + GradScaler)
  - BF16 (brain floating point)

Measures accuracy, wall-clock time, peak memory, and gradient statistics for
each mode.  On CPU every mode runs but tensor-core speed-ups only appear on
Ampere+ GPUs.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("Using CPU — mixed-precision speed-ups require an NVIDIA GPU with tensor cores")
    return dev


def reset_memory_stats(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)


def peak_memory_mb(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return 0.0


# ---------------------------------------------------------------------------
# Simple CNN (same architecture across all runs)
# ---------------------------------------------------------------------------

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # 28->14
        x = self.pool(F.relu(self.conv2(x)))   # 14->7
        x = self.pool(F.relu(self.conv3(x)))   # 7->3
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_loaders(batch_size=256):
    tf = transforms.Compose([transforms.ToTensor(),
                              transforms.Normalize((0.2860,), (0.3530,))])
    train_ds = datasets.FashionMNIST("./data", train=True, download=True, transform=tf)
    test_ds  = datasets.FashionMNIST("./data", train=False, download=True, transform=tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=512, shuffle=False, num_workers=0)
    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Gradient statistics helper
# ---------------------------------------------------------------------------

def collect_grad_stats(model):
    """Return (num_zeros, num_total, min_abs, max_abs) across all grads."""
    zeros, total = 0, 0
    abs_min, abs_max = float("inf"), 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            total += g.numel()
            zeros += (g == 0).sum().item()
            g_abs = g.abs()
            nonzero = g_abs[g_abs > 0]
            if nonzero.numel() > 0:
                abs_min = min(abs_min, nonzero.min().item())
                abs_max = max(abs_max, g_abs.max().item())
    if abs_min == float("inf"):
        abs_min = 0.0
    return zeros, total, abs_min, abs_max


# ---------------------------------------------------------------------------
# Training loops for each precision mode
# ---------------------------------------------------------------------------

def train_fp32(model, loader, optimizer, device):
    """Standard FP32 training — the baseline."""
    model.train()
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(imgs), labels)
        loss.backward()
        optimizer.step()


def train_fp16_manual(model, loader, optimizer, device, loss_scale=1024.0):
    """FP16 with manual static loss scaling.

    Loss is multiplied by a fixed scale before backward so that small
    gradients stay above FP16's minimum representable value (~6e-8).
    After backward, gradients are divided by the same scale.
    """
    model.train()
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            loss = F.cross_entropy(model(imgs), labels)
        scaled_loss = loss * loss_scale
        scaled_loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                p.grad.data /= loss_scale
        optimizer.step()


def train_amp(model, loader, optimizer, device, scaler):
    """AMP with dynamic loss scaling via GradScaler."""
    model.train()
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            loss = F.cross_entropy(model(imgs), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


def train_bf16(model, loader, optimizer, device):
    """BF16 training — same exponent range as FP32, so no loss scaling needed."""
    model.train()
    dtype = torch.bfloat16 if (device.type == "cuda" or hasattr(torch.backends, "mps")) else torch.float32
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
            loss = F.cross_entropy(model(imgs), labels)
        loss.backward()
        optimizer.step()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        preds = model(imgs).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

def run_experiment(mode, train_fn, device, epochs=3, **extra):
    model = SmallCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader, test_loader = get_loaders()

    reset_memory_stats(device)
    t0 = time.time()
    grad_stats_last = None

    for ep in range(epochs):
        if mode == "AMP":
            train_fn(model, train_loader, optimizer, device, extra["scaler"])
        elif mode == "FP16 Manual":
            train_fn(model, train_loader, optimizer, device, loss_scale=extra.get("loss_scale", 1024.0))
        else:
            train_fn(model, train_loader, optimizer, device)

        # Collect gradient stats from last batch of final epoch
        if ep == epochs - 1:
            model.train()
            imgs, labels = next(iter(train_loader))
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            F.cross_entropy(model(imgs), labels).backward()
            grad_stats_last = collect_grad_stats(model)

    elapsed = time.time() - t0
    mem = peak_memory_mb(device)
    acc = evaluate(model, test_loader, device)
    return acc, elapsed, mem, grad_stats_last


def main():
    device = get_device()
    epochs = 3

    print("\n" + "=" * 72)
    print("MIXED PRECISION TRAINING — Fashion-MNIST CNN COMPARISON")
    print("=" * 72)

    modes = [
        ("FP32",        train_fp32,        {}),
        ("FP16 Manual", train_fp16_manual, {"loss_scale": 1024.0}),
        ("AMP",         train_amp,         {"scaler": torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))}),
        ("BF16",        train_bf16,        {}),
    ]

    results = []
    for name, fn, kw in modes:
        print(f"\n--- Training with {name} ({epochs} epochs) ---")
        acc, elapsed, mem, gstats = run_experiment(name, fn, device, epochs=epochs, **kw)
        zeros, total, gmin, gmax = gstats
        zero_pct = 100.0 * zeros / max(total, 1)
        results.append((name, acc, elapsed, mem, zero_pct, gmin, gmax))
        print(f"  Accuracy : {acc:.4f}")
        print(f"  Time     : {elapsed:.1f}s")
        if mem > 0:
            print(f"  Peak mem : {mem:.1f} MB")
        print(f"  Grad stats: {zero_pct:.1f}% zeros | min |g|={gmin:.2e} | max |g|={gmax:.2e}")

    # ----- Summary table -----
    print("\n" + "=" * 72)
    print("RESULTS SUMMARY")
    print("=" * 72)

    header = f"{'Mode':<14} {'Acc':>6} {'Time(s)':>8} {'Mem(MB)':>8} {'GradZero%':>10} {'Notes'}"
    print(header)
    print("-" * len(header))

    base_time = results[0][2]
    for name, acc, elapsed, mem, zpct, gmin, gmax in results:
        speedup = base_time / max(elapsed, 1e-9)
        notes = ""
        if name == "FP32":
            notes = "baseline"
        elif name == "FP16 Manual":
            notes = f"static scale=1024, {speedup:.2f}x"
        elif name == "AMP":
            notes = f"dynamic scaler, {speedup:.2f}x"
        elif name == "BF16":
            notes = f"no scaling needed, {speedup:.2f}x"
        mem_str = f"{mem:.1f}" if mem > 0 else "N/A"
        print(f"{name:<14} {acc:>6.4f} {elapsed:>8.1f} {mem_str:>8} {zpct:>9.1f}% {notes}")

    # ----- Gradient analysis -----
    print("\n" + "=" * 72)
    print("GRADIENT UNDERFLOW ANALYSIS")
    print("=" * 72)
    print("""
In FP16 (IEEE half-precision), the smallest positive normal value is ~6.1e-5
and the smallest subnormal is ~5.96e-8.  Gradients below these thresholds
flush to zero — this is *gradient underflow*.

Loss scaling multiplies the loss by a large constant (e.g. 1024) before
backward, shifting the gradient distribution upward so more values stay
representable.  After backward the gradients are divided by the same factor.

BFloat16 has the same exponent range as FP32 (8 exponent bits) so it rarely
suffers underflow — no loss scaling is needed, simplifying the training loop.

AMP's GradScaler performs *dynamic* loss scaling: it starts high and halves
whenever inf/nan gradients are detected, doubling when training is stable.
This is more robust than a fixed scale factor.
""")

    if device.type == "cpu":
        print("NOTE: On CPU all modes ran in FP32 compute (autocast is a no-op).")
        print("      Actual speed-ups require an NVIDIA GPU with FP16/BF16 tensor cores.")
        print("      On an A100: expect 1.5-2x speed-up and 30-50% memory savings with AMP.")


if __name__ == "__main__":
    main()
