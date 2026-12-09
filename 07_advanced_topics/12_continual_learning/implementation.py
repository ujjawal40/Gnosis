"""
Continual Learning and Catastrophic Forgetting from Scratch
==========================================================

Implements Elastic Weight Consolidation (EWC) and continual learning metrics
entirely in NumPy. Demonstrates why neural networks forget previous tasks and
how constraining important parameters preserves old knowledge.

Key references:
- Kirkpatrick et al. (2017) "Overcoming catastrophic forgetting in neural networks"
- Schwarz et al. (2018) "Progress & Compress: A scalable framework for continual learning"
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


# ============================================================================
# PART 1: Catastrophic Forgetting Demo
# ============================================================================

class SimpleMLP:
    """Minimal MLP for demonstrating continual learning."""

    def __init__(self, layer_sizes: List[int], lr: float = 0.01):
        self.lr = lr
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            w = np.random.randn(layer_sizes[i], layer_sizes[i + 1]) * np.sqrt(2.0 / layer_sizes[i])
            b = np.zeros(layer_sizes[i + 1])
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray]]:
        activations = [x]
        h = x
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ w + b
            h = np.maximum(0, z) if i < len(self.weights) - 1 else z
            activations.append(h)
        return h, activations

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        logits, _ = self.forward(x)
        exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exp_logits / exp_logits.sum(axis=-1, keepdims=True)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=-1)

    def get_flat_params(self) -> np.ndarray:
        return np.concatenate([w.ravel() for w in self.weights] +
                              [b.ravel() for b in self.biases])

    def set_flat_params(self, flat: np.ndarray):
        idx = 0
        for i in range(len(self.weights)):
            size = self.weights[i].size
            self.weights[i] = flat[idx:idx + size].reshape(self.weights[i].shape)
            idx += size
        for i in range(len(self.biases)):
            size = self.biases[i].size
            self.biases[i] = flat[idx:idx + size].reshape(self.biases[i].shape)
            idx += size

    def backward(self, x: np.ndarray, y: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
        """Backprop with cross-entropy loss. Returns (weight_grads, bias_grads, loss)."""
        logits, activations = self.forward(x)
        exp_logits = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp_logits / exp_logits.sum(axis=-1, keepdims=True)

        n = x.shape[0]
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(n), y] = 1.0
        loss = -np.sum(one_hot * np.log(probs + 1e-12)) / n

        delta = (probs - one_hot) / n
        w_grads = []
        b_grads = []

        for i in range(len(self.weights) - 1, -1, -1):
            w_grads.insert(0, activations[i].T @ delta)
            b_grads.insert(0, delta.sum(axis=0))
            if i > 0:
                delta = (delta @ self.weights[i].T) * (activations[i] > 0).astype(float)

        return w_grads, b_grads, loss

    def train_step(self, x: np.ndarray, y: np.ndarray,
                   ewc_penalty_fn=None) -> float:
        w_grads, b_grads, loss = self.backward(x, y)

        if ewc_penalty_fn is not None:
            ewc_w_grads, ewc_b_grads, ewc_loss = ewc_penalty_fn(self)
            loss += ewc_loss
            for i in range(len(w_grads)):
                w_grads[i] += ewc_w_grads[i]
                b_grads[i] += ewc_b_grads[i]

        for i in range(len(self.weights)):
            self.weights[i] -= self.lr * w_grads[i]
            self.biases[i] -= self.lr * b_grads[i]

        return loss


def make_task_data(task_id: int, n_samples: int = 200) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 2D classification data. Each task has a different decision boundary."""
    np.random.seed(task_id * 100)
    x = np.random.randn(n_samples, 2)
    if task_id == 0:
        y = ((x[:, 0] * x[:, 1]) > 0).astype(int)  # XOR-like
    elif task_id == 1:
        y = ((x[:, 0] + x[:, 1]) > 0).astype(int)  # linear boundary
    elif task_id == 2:
        y = ((x[:, 0] ** 2 + x[:, 1] ** 2) > 1).astype(int)  # circular
    else:
        angle = task_id * np.pi / 4
        y = ((x[:, 0] * np.cos(angle) + x[:, 1] * np.sin(angle)) > 0).astype(int)
    return x, y


def demo_catastrophic_forgetting():
    """Show that training on task B destroys task A performance."""
    print("=" * 60)
    print("PART 1: Catastrophic Forgetting Demonstration")
    print("=" * 60)

    x_a, y_a = make_task_data(0, 300)
    x_b, y_b = make_task_data(1, 300)

    model = SimpleMLP([2, 32, 32, 2], lr=0.05)

    for epoch in range(200):
        model.train_step(x_a, y_a)
    acc_a_after_a = np.mean(model.predict(x_a) == y_a)
    print(f"After Task A training: Task A accuracy = {acc_a_after_a:.1%}")

    for epoch in range(200):
        model.train_step(x_b, y_b)
    acc_a_after_b = np.mean(model.predict(x_a) == y_a)
    acc_b_after_b = np.mean(model.predict(x_b) == y_b)

    forgetting = acc_a_after_a - acc_a_after_b
    print(f"After Task B training: Task A accuracy = {acc_a_after_b:.1%}")
    print(f"After Task B training: Task B accuracy = {acc_b_after_b:.1%}")
    print(f"Forgetting (drop in Task A) = {forgetting:.1%}")
    print()


# ============================================================================
# PART 2: Fisher Information Matrix
# ============================================================================

def compute_fisher_diagonal(model: SimpleMLP, x: np.ndarray, y: np.ndarray,
                            n_samples: int = 200) -> Dict[str, List[np.ndarray]]:
    """
    Compute diagonal of the empirical Fisher Information Matrix.

    F_i = E[ (d log p(y|x,theta) / d theta_i)^2 ]

    The Fisher measures parameter importance: high F_i means parameter i
    strongly affects predictions on this data, so changing it would hurt.
    We use the empirical Fisher (gradients of log-likelihood at true labels).
    """
    indices = np.random.choice(len(x), min(n_samples, len(x)), replace=False)
    x_sub, y_sub = x[indices], y[indices]

    fisher_w = [np.zeros_like(w) for w in model.weights]
    fisher_b = [np.zeros_like(b) for b in model.biases]

    for i in range(len(x_sub)):
        xi = x_sub[i:i + 1]
        yi = y_sub[i:i + 1]
        w_grads, b_grads, _ = model.backward(xi, yi)

        for j in range(len(fisher_w)):
            fisher_w[j] += w_grads[j] ** 2
            fisher_b[j] += b_grads[j] ** 2

    n = len(x_sub)
    for j in range(len(fisher_w)):
        fisher_w[j] /= n
        fisher_b[j] /= n

    return {"weights": fisher_w, "biases": fisher_b}


def demo_fisher():
    """Show Fisher information highlights important parameters."""
    print("=" * 60)
    print("PART 2: Fisher Information Matrix")
    print("=" * 60)

    x, y = make_task_data(0, 300)
    model = SimpleMLP([2, 32, 32, 2], lr=0.05)
    for _ in range(200):
        model.train_step(x, y)

    fisher = compute_fisher_diagonal(model, x, y)

    print("Fisher information per layer (mean, max):")
    for i, (fw, fb) in enumerate(zip(fisher["weights"], fisher["biases"])):
        print(f"  Layer {i} weights: mean={fw.mean():.6f}, max={fw.max():.6f}")
        print(f"  Layer {i} biases:  mean={fb.mean():.6f}, max={fb.max():.6f}")

    total_params = sum(w.size for w in model.weights) + sum(b.size for b in model.biases)
    all_fisher = np.concatenate([fw.ravel() for fw in fisher["weights"]] +
                                [fb.ravel() for fb in fisher["biases"]])
    top_10_pct = np.percentile(all_fisher, 90)
    n_important = np.sum(all_fisher > top_10_pct)
    print(f"\nTotal parameters: {total_params}")
    print(f"Top 10% Fisher threshold: {top_10_pct:.6f}")
    print(f"Parameters above threshold: {n_important} ({n_important / total_params:.1%})")
    print("  -> Only a fraction of params are truly important for each task")
    print()


# ============================================================================
# PART 3: EWC (Elastic Weight Consolidation)
# ============================================================================

class EWC:
    """
    Elastic Weight Consolidation (Kirkpatrick et al., 2017).

    After learning task A:
      1. Compute Fisher F_A (parameter importance)
      2. Store optimal parameters theta*_A

    When learning task B, add regularization:
      L_total = L_B(theta) + (lambda/2) * sum_i F_A_i * (theta_i - theta*_A_i)^2

    This penalizes changes to parameters that were important for task A.
    """

    def __init__(self, lam: float = 100.0):
        self.lam = lam
        self.tasks = []  # List of (fisher, stored_params) per task

    def register_task(self, model: SimpleMLP, x: np.ndarray, y: np.ndarray):
        fisher = compute_fisher_diagonal(model, x, y)
        stored_w = [w.copy() for w in model.weights]
        stored_b = [b.copy() for b in model.biases]
        self.tasks.append({
            "fisher": fisher,
            "weights": stored_w,
            "biases": stored_b,
        })

    def penalty(self, model: SimpleMLP) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
        """Compute EWC penalty gradients and loss."""
        w_grads = [np.zeros_like(w) for w in model.weights]
        b_grads = [np.zeros_like(b) for b in model.biases]
        total_loss = 0.0

        for task in self.tasks:
            for i in range(len(model.weights)):
                diff_w = model.weights[i] - task["weights"][i]
                diff_b = model.biases[i] - task["biases"][i]
                fw = task["fisher"]["weights"][i]
                fb = task["fisher"]["biases"][i]

                total_loss += 0.5 * self.lam * np.sum(fw * diff_w ** 2)
                total_loss += 0.5 * self.lam * np.sum(fb * diff_b ** 2)
                w_grads[i] += self.lam * fw * diff_w
                b_grads[i] += self.lam * fb * diff_b

        return w_grads, b_grads, total_loss


def demo_ewc():
    """Show EWC prevents catastrophic forgetting."""
    print("=" * 60)
    print("PART 3: Elastic Weight Consolidation (EWC)")
    print("=" * 60)

    x_a, y_a = make_task_data(0, 300)
    x_b, y_b = make_task_data(1, 300)

    # --- Without EWC (baseline) ---
    model_naive = SimpleMLP([2, 32, 32, 2], lr=0.05)
    np.random.seed(42)
    for _ in range(200):
        model_naive.train_step(x_a, y_a)
    naive_a_before = np.mean(model_naive.predict(x_a) == y_a)
    for _ in range(200):
        model_naive.train_step(x_b, y_b)
    naive_a_after = np.mean(model_naive.predict(x_a) == y_a)
    naive_b_after = np.mean(model_naive.predict(x_b) == y_b)

    # --- With EWC ---
    model_ewc = SimpleMLP([2, 32, 32, 2], lr=0.05)
    np.random.seed(42)
    for _ in range(200):
        model_ewc.train_step(x_a, y_a)
    ewc_a_before = np.mean(model_ewc.predict(x_a) == y_a)

    ewc = EWC(lam=400.0)
    ewc.register_task(model_ewc, x_a, y_a)

    for _ in range(200):
        model_ewc.train_step(x_b, y_b, ewc_penalty_fn=ewc.penalty)
    ewc_a_after = np.mean(model_ewc.predict(x_a) == y_a)
    ewc_b_after = np.mean(model_ewc.predict(x_b) == y_b)

    print(f"{'Method':<12} {'Task A (before B)':<20} {'Task A (after B)':<20} {'Task B':<12} {'Forgetting':<12}")
    print("-" * 76)
    print(f"{'Naive':<12} {naive_a_before:<20.1%} {naive_a_after:<20.1%} {naive_b_after:<12.1%} {naive_a_before - naive_a_after:<12.1%}")
    print(f"{'EWC':<12} {ewc_a_before:<20.1%} {ewc_a_after:<20.1%} {ewc_b_after:<12.1%} {ewc_a_before - ewc_a_after:<12.1%}")
    print()


# ============================================================================
# PART 4: Online EWC
# ============================================================================

class OnlineEWC:
    """
    Online EWC (Schwarz et al., 2018).

    Instead of storing Fisher and params for every previous task separately,
    maintain a running Fisher and a single set of reference params.

    After each task t:
      F_online = gamma * F_online + F_t
      theta*   = theta_t

    This is O(params) memory regardless of number of tasks, vs O(params * tasks)
    for standard EWC.
    """

    def __init__(self, lam: float = 100.0, gamma: float = 0.9):
        self.lam = lam
        self.gamma = gamma
        self.online_fisher_w = None
        self.online_fisher_b = None
        self.stored_w = None
        self.stored_b = None
        self.n_tasks = 0

    def register_task(self, model: SimpleMLP, x: np.ndarray, y: np.ndarray):
        fisher = compute_fisher_diagonal(model, x, y)

        if self.online_fisher_w is None:
            self.online_fisher_w = [fw.copy() for fw in fisher["weights"]]
            self.online_fisher_b = [fb.copy() for fb in fisher["biases"]]
        else:
            for i in range(len(self.online_fisher_w)):
                self.online_fisher_w[i] = self.gamma * self.online_fisher_w[i] + fisher["weights"][i]
                self.online_fisher_b[i] = self.gamma * self.online_fisher_b[i] + fisher["biases"][i]

        self.stored_w = [w.copy() for w in model.weights]
        self.stored_b = [b.copy() for b in model.biases]
        self.n_tasks += 1

    def penalty(self, model: SimpleMLP) -> Tuple[List[np.ndarray], List[np.ndarray], float]:
        if self.online_fisher_w is None:
            return ([np.zeros_like(w) for w in model.weights],
                    [np.zeros_like(b) for b in model.biases], 0.0)

        w_grads = []
        b_grads = []
        total_loss = 0.0

        for i in range(len(model.weights)):
            diff_w = model.weights[i] - self.stored_w[i]
            diff_b = model.biases[i] - self.stored_b[i]
            total_loss += 0.5 * self.lam * np.sum(self.online_fisher_w[i] * diff_w ** 2)
            total_loss += 0.5 * self.lam * np.sum(self.online_fisher_b[i] * diff_b ** 2)
            w_grads.append(self.lam * self.online_fisher_w[i] * diff_w)
            b_grads.append(self.lam * self.online_fisher_b[i] * diff_b)

        return w_grads, b_grads, total_loss


def demo_online_ewc():
    """Compare standard EWC vs Online EWC on 4 sequential tasks."""
    print("=" * 60)
    print("PART 4: Online EWC (Memory-Efficient)")
    print("=" * 60)

    n_tasks = 4
    tasks = [make_task_data(i, 200) for i in range(n_tasks)]
    epochs_per_task = 150

    # Standard EWC
    model_std = SimpleMLP([2, 32, 32, 2], lr=0.05)
    ewc_std = EWC(lam=200.0)
    std_history = []

    for t in range(n_tasks):
        x_t, y_t = tasks[t]
        penalty_fn = ewc_std.penalty if t > 0 else None
        for _ in range(epochs_per_task):
            model_std.train_step(x_t, y_t, ewc_penalty_fn=penalty_fn)
        ewc_std.register_task(model_std, x_t, y_t)
        accs = [np.mean(model_std.predict(tasks[j][0]) == tasks[j][1]) for j in range(n_tasks)]
        std_history.append(accs)

    # Online EWC
    model_online = SimpleMLP([2, 32, 32, 2], lr=0.05)
    ewc_online = OnlineEWC(lam=200.0, gamma=0.9)
    online_history = []

    for t in range(n_tasks):
        x_t, y_t = tasks[t]
        penalty_fn = ewc_online.penalty if t > 0 else None
        for _ in range(epochs_per_task):
            model_online.train_step(x_t, y_t, ewc_penalty_fn=penalty_fn)
        ewc_online.register_task(model_online, x_t, y_t)
        accs = [np.mean(model_online.predict(tasks[j][0]) == tasks[j][1]) for j in range(n_tasks)]
        online_history.append(accs)

    print(f"Memory: Standard EWC stores {len(ewc_std.tasks)} task snapshots")
    print(f"Memory: Online EWC stores 1 running Fisher (constant)")
    print()

    print("Standard EWC — accuracy on each task after learning task t:")
    print(f"{'After task':<12}", end="")
    for j in range(n_tasks):
        print(f"{'Task ' + str(j):<10}", end="")
    print()
    for t in range(n_tasks):
        print(f"{'t=' + str(t):<12}", end="")
        for j in range(n_tasks):
            print(f"{std_history[t][j]:<10.1%}", end="")
        print()

    print("\nOnline EWC — accuracy on each task after learning task t:")
    print(f"{'After task':<12}", end="")
    for j in range(n_tasks):
        print(f"{'Task ' + str(j):<10}", end="")
    print()
    for t in range(n_tasks):
        print(f"{'t=' + str(t):<12}", end="")
        for j in range(n_tasks):
            print(f"{online_history[t][j]:<10.1%}", end="")
        print()
    print()


# ============================================================================
# PART 5: Measuring Continual Learning
# ============================================================================

def compute_cl_metrics(acc_matrix: np.ndarray) -> Dict[str, float]:
    """
    Compute continual learning metrics from task accuracy matrix.

    acc_matrix[i, j] = accuracy on task j after training on tasks 0..i

    Metrics:
    - Average Accuracy (AA): mean of final row
    - Backward Transfer (BWT): how much old tasks degrade
      BWT = (1/(T-1)) * sum_{j<T} (A[T-1,j] - A[j,j])
    - Forward Transfer (FWT): how learning helps future tasks
      FWT = (1/(T-1)) * sum_{j>0} (A[j-1,j] - b_j)
      where b_j is random baseline accuracy
    """
    T = acc_matrix.shape[0]

    avg_accuracy = acc_matrix[-1].mean()

    bwt = 0.0
    for j in range(T - 1):
        bwt += acc_matrix[-1, j] - acc_matrix[j, j]
    bwt /= max(T - 1, 1)

    random_baseline = 0.5  # binary classification
    fwt = 0.0
    for j in range(1, T):
        fwt += acc_matrix[j - 1, j] - random_baseline
    fwt /= max(T - 1, 1)

    return {
        "average_accuracy": avg_accuracy,
        "backward_transfer": bwt,
        "forward_transfer": fwt,
    }


def demo_metrics():
    """Compare continual learning metrics for naive vs EWC vs Online EWC."""
    print("=" * 60)
    print("PART 5: Continual Learning Metrics")
    print("=" * 60)

    n_tasks = 4
    tasks = [make_task_data(i, 200) for i in range(n_tasks)]
    epochs = 150

    methods = {
        "Naive": (None, None),
        "EWC": (EWC(lam=300.0), "standard"),
        "Online EWC": (OnlineEWC(lam=300.0, gamma=0.9), "online"),
    }

    for method_name, (regularizer, reg_type) in methods.items():
        model = SimpleMLP([2, 32, 32, 2], lr=0.05)
        np.random.seed(42)
        acc_matrix = np.zeros((n_tasks, n_tasks))

        for t in range(n_tasks):
            x_t, y_t = tasks[t]
            penalty_fn = None
            if regularizer is not None and t > 0:
                penalty_fn = regularizer.penalty
            for _ in range(epochs):
                model.train_step(x_t, y_t, ewc_penalty_fn=penalty_fn)
            if regularizer is not None:
                regularizer.register_task(model, x_t, y_t)
            for j in range(n_tasks):
                acc_matrix[t, j] = np.mean(model.predict(tasks[j][0]) == tasks[j][1])

        metrics = compute_cl_metrics(acc_matrix)
        print(f"\n{method_name}:")
        print(f"  Average Accuracy:    {metrics['average_accuracy']:.1%}")
        print(f"  Backward Transfer:   {metrics['backward_transfer']:+.1%}"
              f"  {'(less forgetting is better)' if metrics['backward_transfer'] > -0.1 else '(significant forgetting)'}")
        print(f"  Forward Transfer:    {metrics['forward_transfer']:+.1%}")

    print()


# ============================================================================
# Full Demo
# ============================================================================

def demo():
    """Run all continual learning demonstrations."""
    print()
    print("*" * 60)
    print("* CONTINUAL LEARNING AND CATASTROPHIC FORGETTING")
    print("* From Scratch in NumPy")
    print("*" * 60)
    print()

    demo_catastrophic_forgetting()
    demo_fisher()
    demo_ewc()
    demo_online_ewc()
    demo_metrics()

    print("=" * 60)
    print("KEY TAKEAWAYS")
    print("=" * 60)
    print("1. Neural networks suffer catastrophic forgetting: training on")
    print("   new tasks overwrites knowledge of old tasks.")
    print("2. Fisher Information identifies which parameters are important")
    print("   for each task — only a small fraction are critical.")
    print("3. EWC adds a quadratic penalty that resists changes to important")
    print("   parameters, trading off plasticity for stability.")
    print("4. Online EWC maintains a running Fisher, using O(params) memory")
    print("   regardless of number of tasks seen.")
    print("5. Backward Transfer (BWT) quantifies forgetting — EWC improves")
    print("   BWT significantly vs naive sequential training.")


if __name__ == "__main__":
    demo()
