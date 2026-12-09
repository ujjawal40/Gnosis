"""
State Space Models in PyTorch — S4 and Mamba

Implements structured state spaces (S4) with HiPPO initialization and
the Mamba selective SSM architecture. Includes a transformer baseline
for direct comparison.

Key idea: SSMs model sequences as linear dynamical systems
    h'(t) = A h(t) + B x(t)
    y(t)  = C h(t) + D x(t)
Discretized and made input-dependent (Mamba), they rival transformers
at O(N) instead of O(N²) in sequence length.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# S4 Layer — Structured State Space Sequence Model
# ============================================================

def hippo_matrix(n: int) -> torch.Tensor:
    """HiPPO-LegS matrix for optimal polynomial projection of history.

    A_nk = -(2n+1)^{1/2} (2k+1)^{1/2}  if n > k
          -(n+1)                          if n == k
          0                               if n < k
    """
    A = torch.zeros(n, n)
    for i in range(n):
        for j in range(n):
            if i > j:
                A[i, j] = -((2 * i + 1) ** 0.5) * ((2 * j + 1) ** 0.5)
            elif i == j:
                A[i, j] = -(i + 1)
    return A


class S4Layer(nn.Module):
    """Structured State Space layer (simplified S4).

    Supports two modes:
    - recurrent: sequential O(N·d²) — process one step at a time
    - convolutional: parallel O(N·d·log N) — convolve entire sequence via FFT

    Args:
        d_model: input/output dimension
        state_dim: SSM hidden state dimension (N)
        dt_min/dt_max: range for learnable discretization step
    """

    def __init__(self, d_model: int, state_dim: int = 64,
                 dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.state_dim = state_dim

        A = hippo_matrix(state_dim)
        self.register_buffer("A_continuous", A)

        log_dt = torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)
        self.B = nn.Parameter(torch.randn(d_model, state_dim) * 0.01)
        self.C = nn.Parameter(torch.randn(d_model, state_dim) * 0.01)
        self.D = nn.Parameter(torch.ones(d_model))

    def _discretize(self):
        """Zero-order hold discretization: continuous → discrete."""
        dt = self.log_dt.exp()  # (d_model,)
        I = torch.eye(self.state_dim, device=self.A_continuous.device)
        A_bar = torch.exp(dt.unsqueeze(-1) * self.A_continuous.unsqueeze(0))
        B_bar = self.B * dt.unsqueeze(-1)
        return A_bar, B_bar

    def forward_recurrent(self, x: torch.Tensor) -> torch.Tensor:
        """Sequential mode: (batch, seq_len, d_model) → (batch, seq_len, d_model)."""
        batch, seq_len, _ = x.shape
        A_bar, B_bar = self._discretize()

        h = torch.zeros(batch, self.d_model, self.state_dim, device=x.device)
        outputs = []
        for t in range(seq_len):
            x_t = x[:, t, :]  # (batch, d_model)
            h = h * A_bar.unsqueeze(0) + x_t.unsqueeze(-1) * B_bar.unsqueeze(0)
            y_t = (h * self.C.unsqueeze(0)).sum(-1) + x_t * self.D
            outputs.append(y_t)
        return torch.stack(outputs, dim=1)

    def forward_conv(self, x: torch.Tensor) -> torch.Tensor:
        """Convolutional mode: build kernel, convolve via FFT."""
        batch, seq_len, d_model = x.shape
        A_bar, B_bar = self._discretize()

        # Build convolution kernel: K[t] = C @ A_bar^t @ B_bar
        kernel = []
        A_power = torch.ones_like(A_bar)
        for t in range(seq_len):
            k_t = (self.C * A_power * B_bar).sum(-1)  # (d_model,)
            kernel.append(k_t)
            A_power = A_power * A_bar
        kernel = torch.stack(kernel, dim=-1)  # (d_model, seq_len)

        # FFT convolution (per channel)
        x_perm = x.transpose(1, 2)  # (batch, d_model, seq_len)
        k_f = torch.fft.rfft(kernel, n=2 * seq_len)
        x_f = torch.fft.rfft(x_perm, n=2 * seq_len)
        y = torch.fft.irfft(k_f.unsqueeze(0) * x_f, n=2 * seq_len)[..., :seq_len]
        y = y.transpose(1, 2)
        return y + x * self.D

    def forward(self, x: torch.Tensor, mode: str = "conv") -> torch.Tensor:
        if mode == "recurrent":
            return self.forward_recurrent(x)
        return self.forward_conv(x)


# ============================================================
# Mamba Block — Selective State Space Model
# ============================================================

class MambaBlock(nn.Module):
    """Mamba block with selective (input-dependent) SSM.

    Architecture:
        x → linear → [branch1: conv1d → SiLU → SSM]
                      [branch2: SiLU gate        ]
                   → branch1 * branch2 → linear → + residual

    The key innovation: B, C, and delta are functions of the input,
    giving the model data-dependent selectivity — it can choose what
    to remember and what to forget at each timestep.

    Args:
        d_model: model dimension
        d_state: SSM state expansion factor (N)
        d_conv: local convolution width
        expand: expansion factor for inner dimension
    """

    def __init__(self, d_model: int, d_state: int = 16,
                 d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_model * expand
        self.d_state = d_state

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, d_conv,
            padding=d_conv - 1, groups=self.d_inner, bias=True,
        )

        # SSM parameters projected from input (selective)
        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)
                                            .unsqueeze(0).expand(self.d_inner, -1)))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def selective_scan(self, x: torch.Tensor, B: torch.Tensor,
                       C: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Input-dependent SSM scan.

        Args:
            x: (batch, seq_len, d_inner)
            B: (batch, seq_len, d_state) — input-dependent
            C: (batch, seq_len, d_state) — input-dependent
            delta: (batch, seq_len, d_inner) — input-dependent step size
        """
        batch, seq_len, d_inner = x.shape
        A = -self.A_log.exp()  # (d_inner, d_state)

        # Discretize per-step
        delta_A = torch.exp(delta.unsqueeze(-1) * A)  # (batch, seq, d_inner, d_state)
        delta_B = delta.unsqueeze(-1) * B.unsqueeze(2)  # (batch, seq, d_inner, d_state)

        h = torch.zeros(batch, d_inner, self.d_state, device=x.device)
        outputs = []
        for t in range(seq_len):
            h = h * delta_A[:, t] + x[:, t].unsqueeze(-1) * delta_B[:, t]
            y_t = (h * C[:, t].unsqueeze(1)).sum(-1)
            outputs.append(y_t)
        return torch.stack(outputs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)

        # Project and split into two branches
        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)

        # Branch 1: conv → SiLU → selective SSM
        x_branch = x_branch.transpose(1, 2)
        x_branch = self.conv1d(x_branch)[:, :, :x.shape[1]]
        x_branch = x_branch.transpose(1, 2)
        x_branch = F.silu(x_branch)

        # Compute input-dependent SSM params
        ssm_params = self.x_proj(x_branch)
        B = ssm_params[..., :self.d_state]
        C = ssm_params[..., self.d_state:2 * self.d_state]
        delta = F.softplus(ssm_params[..., -1:].expand(-1, -1, self.d_inner))

        y = self.selective_scan(x_branch, B, C, delta) + x_branch * self.D

        # Branch 2: gate
        y = y * F.silu(z)
        return self.out_proj(y) + residual


# ============================================================
# Mamba Model — Full sequence classifier
# ============================================================

class MambaModel(nn.Module):
    """Stack of Mamba blocks for sequence classification.

    Architecture: Embedding → N × MambaBlock → mean pool → classifier
    """

    def __init__(self, vocab_size: int, d_model: int = 128,
                 n_layers: int = 4, d_state: int = 16,
                 num_classes: int = 10):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            MambaBlock(d_model, d_state=d_state) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, seq_len) → (batch, num_classes)"""
        h = self.embedding(x)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        h = h.mean(dim=1)
        return self.classifier(h)


# ============================================================
# Transformer Baseline — same parameter budget
# ============================================================

class SimpleTransformerBaseline(nn.Module):
    """Transformer for sequence classification — comparison target for Mamba.

    Uses standard multi-head self-attention with O(N²) complexity.
    """

    def __init__(self, vocab_size: int, d_model: int = 128,
                 n_layers: int = 4, n_heads: int = 4,
                 num_classes: int = 10, max_len: int = 1024):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            batch_first=True, dropout=0.1,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, seq_len) → (batch, num_classes)"""
        seq_len = x.shape[1]
        h = self.embedding(x) + self.pos_encoding[:, :seq_len]
        h = self.encoder(h)
        h = self.norm(h)
        h = h.mean(dim=1)
        return self.classifier(h)
