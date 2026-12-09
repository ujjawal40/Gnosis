"""
Continual Learning — PyTorch Implementation
============================================
EWC regularization, progressive networks, and forgetting metrics.
"""

import copy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


class ContinualMLP(nn.Module):
    """MLP that tracks per-parameter Fisher information for EWC."""

    def __init__(self, input_dim: int = 784, hidden_dims: list = None,
                 output_dim: int = 10):
        super().__init__()
        hidden_dims = hidden_dims or [256, 128]
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.view(x.size(0), -1))


class EWCRegularizer:
    """Elastic Weight Consolidation (Kirkpatrick et al. 2017).

    After each task, estimate the Fisher information diagonal and store
    a snapshot of the parameters.  The EWC penalty is:
        L_ewc = (lambda/2) * sum_i F_i * (theta_i - theta_star_i)^2
    """

    def __init__(self, model: nn.Module, ewc_lambda: float = 400.0):
        self.model = model
        self.ewc_lambda = ewc_lambda
        self.task_fishers: list[dict[str, torch.Tensor]] = []
        self.task_params: list[dict[str, torch.Tensor]] = []

    def compute_fisher(self, dataloader: DataLoader,
                       num_samples: int = 200) -> dict[str, torch.Tensor]:
        """Estimate diagonal Fisher from empirical log-likelihood gradients."""
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()
                  if p.requires_grad}
        self.model.eval()
        count = 0
        for x, y in dataloader:
            if count >= num_samples:
                break
            device = next(self.model.parameters()).device
            x, y = x.to(device), y.to(device)
            self.model.zero_grad()
            logits = self.model(x)
            log_probs = F.log_softmax(logits, dim=1)
            # Sample from model's own distribution for Fisher
            labels = torch.multinomial(log_probs.exp(), 1).squeeze(1)
            loss = F.nll_loss(log_probs, labels)
            loss.backward()
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data.pow(2) * x.size(0)
            count += x.size(0)
        for n in fisher:
            fisher[n] /= max(count, 1)
        return fisher

    def register_task(self, dataloader: DataLoader, num_samples: int = 200):
        """Store Fisher and parameters after finishing a task."""
        fisher = self.compute_fisher(dataloader, num_samples)
        self.task_fishers.append(fisher)
        self.task_params.append(
            {n: p.data.clone() for n, p in self.model.named_parameters()
             if p.requires_grad})

    def penalty(self) -> torch.Tensor:
        """EWC penalty summed over all previous tasks."""
        loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        for fisher, params in zip(self.task_fishers, self.task_params):
            for n, p in self.model.named_parameters():
                if n in fisher:
                    loss += (fisher[n] * (p - params[n]).pow(2)).sum()
        return (self.ewc_lambda / 2) * loss


class OnlineEWCRegularizer:
    """Online EWC — running Fisher accumulation across tasks.

    Instead of storing a separate Fisher per task, maintain a running
    Fisher with exponential decay: F_online = gamma * F_online + F_new.
    """

    def __init__(self, model: nn.Module, ewc_lambda: float = 400.0,
                 gamma: float = 0.9):
        self.model = model
        self.ewc_lambda = ewc_lambda
        self.gamma = gamma
        self.online_fisher: Optional[dict[str, torch.Tensor]] = None
        self.stored_params: Optional[dict[str, torch.Tensor]] = None
        self._helper = EWCRegularizer(model, ewc_lambda)

    def register_task(self, dataloader: DataLoader, num_samples: int = 200):
        new_fisher = self._helper.compute_fisher(dataloader, num_samples)
        if self.online_fisher is None:
            self.online_fisher = new_fisher
        else:
            for n in self.online_fisher:
                self.online_fisher[n] = (self.gamma * self.online_fisher[n]
                                         + new_fisher[n])
        self.stored_params = {
            n: p.data.clone() for n, p in self.model.named_parameters()
            if p.requires_grad}

    def penalty(self) -> torch.Tensor:
        if self.online_fisher is None:
            return torch.tensor(0.0, device=next(self.model.parameters()).device)
        loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        for n, p in self.model.named_parameters():
            if n in self.online_fisher:
                loss += (self.online_fisher[n]
                         * (p - self.stored_params[n]).pow(2)).sum()
        return (self.ewc_lambda / 2) * loss


class ProgressiveColumn(nn.Module):
    """One column of a progressive network with lateral connections."""

    def __init__(self, input_dim: int, hidden_dims: list, output_dim: int,
                 lateral_dims: list = None):
        super().__init__()
        lateral_dims = lateral_dims or []
        self.layers = nn.ModuleList()
        self.lateral = nn.ModuleList()
        prev = input_dim
        for i, h in enumerate(hidden_dims):
            self.layers.append(nn.Linear(prev, h))
            lat_input = sum(lateral_dims[j] if j < len(lateral_dims) else 0
                            for j in range(min(i, len(lateral_dims))))
            if lat_input > 0:
                self.lateral.append(nn.Linear(lat_input, h, bias=False))
            else:
                self.lateral.append(None)
            prev = h
        self.head = nn.Linear(prev, output_dim)

    def forward(self, x: torch.Tensor,
                lateral_activations: list = None) -> tuple:
        lateral_activations = lateral_activations or []
        activations = []
        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h)
            if (self.lateral[i] is not None and lateral_activations
                    and i < len(lateral_activations)
                    and lateral_activations[i] is not None):
                h = h + self.lateral[i](lateral_activations[i])
            h = F.relu(h)
            activations.append(h)
        return self.head(h), activations


class ProgressiveNetwork(nn.Module):
    """Progressive Neural Networks (Rusu et al. 2016) — simplified.

    Adds a new column per task.  Previous columns are frozen; lateral
    connections feed information from old columns to new ones.
    """

    def __init__(self, input_dim: int = 784, hidden_dims: list = None,
                 output_dim: int = 10):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims or [128, 64]
        self.output_dim = output_dim
        self.columns = nn.ModuleList()
        self.active_column = -1

    def add_task(self):
        lateral_dims = [self.hidden_dims] * len(self.columns)
        # Freeze previous columns
        for col in self.columns:
            for p in col.parameters():
                p.requires_grad = False
        col = ProgressiveColumn(
            self.input_dim, self.hidden_dims, self.output_dim,
            lateral_dims=[self.hidden_dims] * len(self.columns))
        self.columns.append(col)
        self.active_column = len(self.columns) - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_flat = x.view(x.size(0), -1)
        all_activations = []
        for col in self.columns[:-1]:
            with torch.no_grad():
                _, acts = col(x_flat)
            all_activations.append(acts)
        # Lateral input: concatenate activations from all previous columns per layer
        lateral = None
        if all_activations:
            n_layers = len(self.hidden_dims)
            lateral = []
            for layer_idx in range(n_layers):
                parts = [acts[layer_idx] for acts in all_activations
                         if layer_idx < len(acts)]
                lateral.append(torch.cat(parts, dim=1) if parts else None)
        logits, _ = self.columns[-1](x_flat, lateral)
        return logits


@dataclass
class ContinualLearningTrainer:
    """Train a model sequentially on tasks with optional EWC."""

    model: nn.Module = None
    ewc: Optional[EWCRegularizer] = None
    lr: float = 1e-3
    epochs_per_task: int = 5

    def train_task(self, train_loader: DataLoader,
                   task_id: int = 0) -> list[float]:
        device = next(self.model.parameters()).device
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.lr)
        self.model.train()
        losses = []
        for epoch in range(self.epochs_per_task):
            epoch_loss = 0.0
            count = 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = F.cross_entropy(self.model(x), y)
                if self.ewc is not None:
                    loss = loss + self.ewc.penalty()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * x.size(0)
                count += x.size(0)
            losses.append(epoch_loss / max(count, 1))
        if self.ewc is not None:
            self.ewc.register_task(train_loader)
        return losses


class ForgettingMetrics:
    """Compute continual learning metrics from a task accuracy matrix.

    R[i, j] = accuracy on task j after training on task i.
    """

    def __init__(self, num_tasks: int):
        self.num_tasks = num_tasks
        self.R = np.zeros((num_tasks, num_tasks))

    def record(self, trained_through_task: int, eval_task: int, accuracy: float):
        self.R[trained_through_task, eval_task] = accuracy

    def average_accuracy(self) -> float:
        """Average accuracy after all tasks: mean of last row."""
        return float(self.R[-1].mean())

    def backward_transfer(self) -> float:
        """Average drop in accuracy on old tasks after learning new ones.

        BWT = (1/(T-1)) * sum_{j<T} [R[T-1, j] - R[j, j]]
        Negative = forgetting.
        """
        T = self.num_tasks
        if T < 2:
            return 0.0
        bwt = sum(self.R[T - 1, j] - self.R[j, j] for j in range(T - 1))
        return float(bwt / (T - 1))

    def forward_transfer(self) -> float:
        """Average improvement on future tasks from prior knowledge.

        FWT = (1/(T-1)) * sum_{j>0} [R[j-1, j] - b_j]
        where b_j is random baseline accuracy.
        """
        T = self.num_tasks
        if T < 2:
            return 0.0
        fwt = sum(self.R[j - 1, j] for j in range(1, T))
        return float(fwt / (T - 1))

    def summary(self) -> str:
        lines = ["Task Accuracy Matrix R[i,j]:"]
        header = "        " + "  ".join(f"Task {j}" for j in range(self.num_tasks))
        lines.append(header)
        for i in range(self.num_tasks):
            row = f"After {i}: " + "  ".join(f"{self.R[i, j]:.3f}"
                                              for j in range(self.num_tasks))
            lines.append(row)
        lines.append(f"\nAverage Accuracy: {self.average_accuracy():.4f}")
        lines.append(f"Backward Transfer: {self.backward_transfer():.4f}")
        lines.append(f"Forward Transfer: {self.forward_transfer():.4f}")
        return "\n".join(lines)
