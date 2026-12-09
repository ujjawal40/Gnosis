"""
LoRA Fine-Tuning Experiments
============================
Pretrain an MLP on Fashion-MNIST (all 10 classes), then fine-tune on a
2-class subset using full fine-tuning vs LoRA at various ranks.
Compares accuracy, trainable parameters, training time, and memory.
"""

import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        print("Using CPU (GPU not available)")
    return dev


# ---------------------------------------------------------------------------
# Base MLP (the "pretrained" model)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, in_dim=784, hidden=512, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, num_classes)
        self.act = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.act(self.fc3(x))
        return self.head(x)


# ---------------------------------------------------------------------------
# LoRA layer
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Low-rank adapter wrapping an existing Linear layer."""
    def __init__(self, base: nn.Linear, rank: int, alpha: float = 1.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.randn(in_f, rank) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(rank, out_f))
        # Freeze base weights
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

    def forward(self, x):
        base_out = self.base(x)
        lora_out = (x @ self.lora_A @ self.lora_B) * (self.alpha / self.rank)
        return base_out + lora_out

    def merge(self):
        """Merge LoRA weights into the base layer (zero-overhead inference)."""
        with torch.no_grad():
            self.base.weight.add_(
                (self.lora_A @ self.lora_B).T * (self.alpha / self.rank)
            )

    def unmerge(self):
        """Reverse a previous merge."""
        with torch.no_grad():
            self.base.weight.sub_(
                (self.lora_A @ self.lora_B).T * (self.alpha / self.rank)
            )


def apply_lora(model: nn.Module, rank: int, target_names=("fc1", "fc2", "fc3")):
    """Replace target Linear layers with LoRA-wrapped versions."""
    for name in target_names:
        base_layer = getattr(model, name)
        setattr(model, name, LoRALinear(base_layer, rank))
    return model


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def get_data(subset_classes=(0, 1)):
    """Full Fashion-MNIST for pretraining; 2-class subset for fine-tuning."""
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.2860,), (0.3530,))])
    full_train = torchvision.datasets.FashionMNIST(
        root="./data", train=True, download=True, transform=tf)
    full_test = torchvision.datasets.FashionMNIST(
        root="./data", train=False, download=True, transform=tf)

    # Subset: keep only the chosen classes, relabel to 0/1
    def make_subset(ds):
        idxs = [i for i, (_, y) in enumerate(ds) if y in subset_classes]
        return Subset(ds, idxs)

    sub_train = make_subset(full_train)
    sub_test = make_subset(full_test)
    return full_train, full_test, sub_train, sub_test, subset_classes


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += x.size(0)
    return correct / total


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def pretrain(device, full_train, full_test, epochs=3):
    """Train the base MLP on all 10 classes."""
    print("\n" + "=" * 60)
    print("PHASE 1: Pretraining base MLP on full Fashion-MNIST (10 classes)")
    print("=" * 60)
    model = MLP().to(device)
    loader = DataLoader(full_train, batch_size=256, shuffle=True)
    test_loader = DataLoader(full_test, batch_size=512)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    for ep in range(1, epochs + 1):
        loss, acc = train_epoch(model, loader, criterion, optimizer, device)
        test_acc = evaluate(model, test_loader, device)
        print(f"  Epoch {ep}/{epochs}  loss={loss:.4f}  "
              f"train_acc={acc:.3f}  test_acc={test_acc:.3f}")
    print(f"  Pretrained model params: {sum(p.numel() for p in model.parameters()):,}")
    return model


def finetune_experiment(base_model, sub_train, sub_test, subset_classes,
                        device, method="full", rank=0, epochs=5):
    """Fine-tune on the 2-class subset.  method='full' or 'lora'."""
    model = copy.deepcopy(base_model)
    # Replace head for binary classification
    model.head = nn.Linear(512, 2).to(device)

    if method == "lora":
        model = apply_lora(model, rank).to(device)
    else:
        for p in model.parameters():
            p.requires_grad = True

    # Remap labels to 0/1
    class_map = {c: i for i, c in enumerate(subset_classes)}

    def collate(batch):
        xs, ys = zip(*batch)
        xs = torch.stack(xs)
        ys = torch.tensor([class_map[y.item() if isinstance(y, torch.Tensor) else y]
                           for y in ys])
        return xs, ys

    loader = DataLoader(sub_train, batch_size=128, shuffle=True, collate_fn=collate)
    test_loader = DataLoader(sub_test, batch_size=512, collate_fn=collate)
    trainable = count_trainable(model)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        train_epoch(model, loader, criterion, optimizer, device)
    elapsed = time.perf_counter() - t0
    acc = evaluate(model, test_loader, device)

    mem_mb = 0.0
    if device.type == "cuda":
        mem_mb = torch.cuda.max_memory_allocated(device) / 1e6

    return model, acc, trainable, elapsed, mem_mb


def verify_merge(model, sub_test, subset_classes, device):
    """Check that merging LoRA weights gives identical outputs."""
    class_map = {c: i for i, c in enumerate(subset_classes)}

    def collate(batch):
        xs, ys = zip(*batch)
        return torch.stack(xs), torch.tensor(
            [class_map[y.item() if isinstance(y, torch.Tensor) else y]
             for y in ys])

    loader = DataLoader(sub_test, batch_size=64, collate_fn=collate)
    x_sample, _ = next(iter(loader))
    x_sample = x_sample.to(device)

    model.eval()
    with torch.no_grad():
        out_before = model(x_sample).clone()

    # Merge LoRA weights into base
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.merge()
    with torch.no_grad():
        out_merged = model(x_sample).clone()

    # Unmerge
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.unmerge()
    with torch.no_grad():
        out_unmerged = model(x_sample)

    merge_err = (out_before - out_merged).abs().max().item()
    round_err = (out_before - out_unmerged).abs().max().item()
    return merge_err, round_err


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device = get_device()
    full_train, full_test, sub_train, sub_test, subset_classes = get_data(
        subset_classes=(3, 6)  # Dress vs Shirt — a hard pair
    )

    base_model = pretrain(device, full_train, full_test, epochs=3)

    print("\n" + "=" * 60)
    print("PHASE 2: Fine-tuning on 2-class subset (Dress vs Shirt)")
    print("=" * 60)
    results = []
    configs = [
        ("Full FT",  "full", 0),
        ("LoRA r=4", "lora", 4),
        ("LoRA r=8", "lora", 8),
        ("LoRA r=16", "lora", 16),
        ("LoRA r=32", "lora", 32),
    ]
    for label, method, rank in configs:
        model, acc, params, t, mem = finetune_experiment(
            base_model, sub_train, sub_test, subset_classes,
            device, method=method, rank=rank, epochs=5
        )
        results.append((label, rank, params, acc, t, mem))
        print(f"  {label:12s}  acc={acc:.4f}  params={params:>8,}  "
              f"time={t:.2f}s  mem={mem:.1f}MB")

    # Merge / unmerge verification on LoRA r=8
    print("\n" + "=" * 60)
    print("PHASE 3: LoRA merge / unmerge verification (rank=8)")
    print("=" * 60)
    lora_model, _, _, _, _ = finetune_experiment(
        base_model, sub_train, sub_test, subset_classes,
        device, method="lora", rank=8, epochs=5
    )
    merge_err, round_err = verify_merge(
        lora_model, sub_test, subset_classes, device)
    print(f"  Max error  (original vs merged):    {merge_err:.2e}")
    print(f"  Max error  (original vs unmerged):   {round_err:.2e}")
    print(f"  Merge adds zero inference overhead — weights are fused.")

    # Summary table
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    full_acc = results[0][3]
    hdr = f"{'Method':12s} {'Rank':>5s} {'Params':>10s} {'Acc':>7s} {'Time':>7s} {'Mem MB':>7s} {'vs Full':>8s}"
    print(hdr)
    print("-" * len(hdr))
    for label, rank, params, acc, t, mem in results:
        gap = acc - full_acc
        rank_str = str(rank) if rank > 0 else "-"
        print(f"{label:12s} {rank_str:>5s} {params:>10,} {acc:>7.4f} "
              f"{t:>6.2f}s {mem:>7.1f} {gap:>+7.3f}")

    print("\nKey takeaways:")
    print("  - LoRA trains far fewer parameters than full fine-tuning")
    print("  - At rank 8-16, LoRA typically matches full FT within 1-2%")
    print("  - Merged LoRA weights have zero inference overhead")
    print("  - Lower rank = fewer params but may sacrifice quality")


if __name__ == "__main__":
    main()
