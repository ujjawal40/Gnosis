"""
Continual Learning Experiments — Sequential MNIST with EWC

Trains an MLP on 5 sequential MNIST tasks (digit pairs: 0-1, 2-3, 4-5, 6-7, 8-9).
Compares naive sequential training vs EWC vs Online EWC, measuring catastrophic
forgetting through a task accuracy matrix and backward/forward transfer metrics.
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as transforms


def get_device():
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    return device


class SimpleMLP(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=256, output_dim=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x.view(x.size(0), -1))


def compute_fisher(model, dataloader, device, num_samples=1000):
    """Estimate diagonal Fisher Information Matrix from data."""
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.eval()
    count = 0
    for x, y in dataloader:
        if count >= num_samples:
            break
        x, y = x.to(device), y.to(device)
        model.zero_grad()
        out = model(x)
        loss = nn.functional.cross_entropy(out, y)
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.data.pow(2) * x.size(0)
        count += x.size(0)
    for n in fisher:
        fisher[n] /= count
    return fisher


def ewc_penalty(model, fisher, old_params, ewc_lambda):
    """Compute EWC regularization: lambda/2 * sum F_i * (theta_i - theta_i*)^2."""
    loss = 0.0
    for n, p in model.named_parameters():
        if n in fisher:
            loss += (fisher[n] * (p - old_params[n]).pow(2)).sum()
    return 0.5 * ewc_lambda * loss


def get_task_data(dataset, task_id):
    """Extract samples for a task (digit pair)."""
    digit_a, digit_b = task_id * 2, task_id * 2 + 1
    indices = [i for i, (_, y) in enumerate(dataset) if y in (digit_a, digit_b)]
    return Subset(dataset, indices)


def evaluate_task(model, dataset, task_id, device):
    """Evaluate accuracy on a specific task's digits."""
    subset = get_task_data(dataset, task_id)
    loader = DataLoader(subset, batch_size=256, shuffle=False)
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total if total > 0 else 0.0


def train_sequential(model, train_set, test_set, device, num_tasks=5,
                     epochs=5, lr=1e-3, ewc_lambda=0.0, online=False):
    """Train model sequentially on tasks, optionally with EWC."""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    acc_matrix = np.zeros((num_tasks, num_tasks))

    fisher_acc = None
    old_params = None

    for task in range(num_tasks):
        task_data = get_task_data(train_set, task)
        loader = DataLoader(task_data, batch_size=128, shuffle=True)

        model.train()
        for epoch in range(epochs):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(x), y)
                if ewc_lambda > 0 and fisher_acc is not None:
                    loss += ewc_penalty(model, fisher_acc, old_params, ewc_lambda)
                loss.backward()
                optimizer.step()

        # Compute Fisher for this task
        if ewc_lambda > 0:
            new_fisher = compute_fisher(model, loader, device)
            if online and fisher_acc is not None:
                # Online EWC: running average of Fisher matrices
                for n in new_fisher:
                    fisher_acc[n] = 0.5 * fisher_acc[n] + 0.5 * new_fisher[n]
            else:
                fisher_acc = new_fisher
            old_params = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}

        # Evaluate on all tasks seen so far
        for t in range(num_tasks):
            acc_matrix[task, t] = evaluate_task(model, test_set, t, device)

    return acc_matrix


def compute_metrics(acc_matrix, num_tasks=5):
    """Compute continual learning metrics from the accuracy matrix."""
    # Average Accuracy after all tasks
    avg_acc = np.mean([acc_matrix[num_tasks - 1, t] for t in range(num_tasks)])

    # Backward Transfer (forgetting): how much previous tasks degrade
    bwt = 0.0
    count = 0
    for t in range(num_tasks - 1):
        bwt += acc_matrix[num_tasks - 1, t] - acc_matrix[t, t]
        count += 1
    bwt = bwt / count if count > 0 else 0.0

    # Forward Transfer: performance on future tasks before training on them
    fwt = 0.0
    count = 0
    for t in range(1, num_tasks):
        fwt += acc_matrix[t - 1, t]  # accuracy on task t after training tasks 0..t-1
        count += 1
    fwt = fwt / count if count > 0 else 0.0

    return avg_acc, bwt, fwt


def print_acc_matrix(matrix, label):
    """Print the task accuracy matrix."""
    num_tasks = matrix.shape[0]
    print(f"\n  {label} — Task Accuracy Matrix (rows=after training task i, cols=task j accuracy)")
    header = "         " + "  ".join(f"Task {t}" for t in range(num_tasks))
    print(header)
    for i in range(num_tasks):
        row = f"  After {i}: " + "  ".join(f"{matrix[i, j]:.3f}" for j in range(num_tasks))
        print(row)


def main():
    device = get_device()
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train_set = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_set = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=transform)

    num_tasks = 5
    print("\n" + "=" * 70)
    print("CONTINUAL LEARNING: Sequential MNIST (5 tasks, 2 digits each)")
    print("Tasks: [0,1] -> [2,3] -> [4,5] -> [6,7] -> [8,9]")
    print("=" * 70)

    # --- Experiment 1: Naive vs EWC vs Online EWC ---
    print("\n--- Experiment 1: Comparing Methods ---")
    results = {}

    for method, lam, online in [("Naive", 0.0, False), ("EWC", 100.0, False), ("Online EWC", 100.0, True)]:
        print(f"\n  Training with {method} (lambda={lam})...")
        model = SimpleMLP().to(device)
        t0 = time.time()
        acc_matrix = train_sequential(model, train_set, test_set, device,
                                      num_tasks=num_tasks, ewc_lambda=lam, online=online)
        elapsed = time.time() - t0
        avg_acc, bwt, fwt = compute_metrics(acc_matrix, num_tasks)
        results[method] = (avg_acc, bwt, fwt, elapsed, acc_matrix)
        print_acc_matrix(acc_matrix, method)

    print("\n  Method Comparison:")
    print(f"  {'Method':<15} {'Avg Acc':>8} {'BWT (forgetting)':>17} {'FWT':>8} {'Time':>8}")
    print(f"  {'-'*58}")
    for method, (avg_acc, bwt, fwt, elapsed, _) in results.items():
        print(f"  {method:<15} {avg_acc:>8.4f} {bwt:>17.4f} {fwt:>8.4f} {elapsed:>7.1f}s")

    # --- Experiment 2: EWC Lambda Ablation ---
    print("\n\n--- Experiment 2: EWC Lambda Ablation ---")
    print("  Sweeping lambda to find the forgetting-plasticity tradeoff...\n")

    lambdas = [0, 10, 100, 1000, 10000]
    ablation = []

    for lam in lambdas:
        model = SimpleMLP().to(device)
        acc_matrix = train_sequential(model, train_set, test_set, device,
                                      num_tasks=num_tasks, ewc_lambda=float(lam))
        avg_acc, bwt, fwt = compute_metrics(acc_matrix, num_tasks)
        final_task_acc = acc_matrix[num_tasks - 1, num_tasks - 1]
        first_task_retained = acc_matrix[num_tasks - 1, 0]
        ablation.append((lam, avg_acc, bwt, final_task_acc, first_task_retained))
        print(f"  lambda={lam:>6}: avg_acc={avg_acc:.4f}, BWT={bwt:+.4f}, "
              f"task0_retained={first_task_retained:.4f}, task4_acc={final_task_acc:.4f}")

    print(f"\n  {'Lambda':>8} {'Avg Acc':>8} {'BWT':>8} {'Task 0 Ret.':>11} {'Task 4 Acc':>10}")
    print(f"  {'-'*50}")
    for lam, avg_acc, bwt, final_task_acc, first_ret in ablation:
        print(f"  {lam:>8} {avg_acc:>8.4f} {bwt:>+8.4f} {first_ret:>11.4f} {final_task_acc:>10.4f}")

    print("\n  Key Insight:")
    print("  - lambda=0: catastrophic forgetting — new tasks overwrite old knowledge")
    print("  - lambda too high: plasticity loss — model can't learn new tasks")
    print("  - Optimal lambda balances stability (remembering) vs plasticity (learning)")

    print("\n" + "=" * 70)
    print("TAKEAWAYS")
    print("=" * 70)
    print("  1. Naive sequential training suffers catastrophic forgetting")
    print("  2. EWC adds a quadratic penalty anchoring weights near old-task optima")
    print("  3. Online EWC uses a running Fisher average — more scalable to many tasks")
    print("  4. The stability-plasticity tradeoff is controlled by lambda")
    print("  5. No single lambda is universally optimal — it depends on task similarity")


if __name__ == "__main__":
    main()
