"""
Multi-Marginal Optimal Transport (MMOT) with Gaussian Kernel (MMD Loss)
========================================================================
Learns two-stage distribution transport
    start ~ N(0, 1)  -->  middle ~ N(3, 1)  -->  target ~ N(10, 1)
using two neural networks (net1, net2).

Loss function: MMD^2 (Maximum Mean Discrepancy with Gaussian kernel)
             + continuity regularization (distance penalty between adjacent distributions)
"""

import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

# ── Hyperparameters ────────────────────────────────────────────────────────────
HIDDEN1     = 1000      # units in the 1st hidden layer
HIDDEN2     = 128       # units in the 2nd hidden layer
HIDDEN3     = 64        # units in the 3rd hidden layer
S_SIZE      = 2         # input / output dimensionality
N_SAMPLES   = 1000      # total number of data samples
TEST_SIZE   = 500       # number of test samples
BATCH_SIZE  = 500       # mini-batch size
LR          = 1e-4      # learning rate
NUM_EPOCHS  = 3000      # number of training epochs
REG_WEIGHT  = 1e-4      # weight for the continuity regularization term
MMD_WEIGHT  = 1e-2      # weight for the MMD loss term

# ── Device configuration ───────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model definition ───────────────────────────────────────────────────────────
class MLP(nn.Module):
    """
    Simple fully-connected neural network (MLP).
    Net1 and Net2 share the same architecture, so a single class is used for both.
    """

    def __init__(self, in_dim: int = S_SIZE, out_dim: int = S_SIZE):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, HIDDEN1),
            nn.ReLU(),
            nn.Linear(HIDDEN1, HIDDEN2),
            nn.ReLU(),
            nn.Linear(HIDDEN2, HIDDEN3),
            nn.ReLU(),
            nn.Linear(HIDDEN3, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── Loss function (MMD^2) ──────────────────────────────────────────────────────
class MMDLoss(nn.Module):
    """
    Maximum Mean Discrepancy squared (MMD^2) loss with a Gaussian kernel.

    MMD^2(P, Q) = E_{x,x'~P}[k(x,x')] + E_{y,y'~Q}[k(y,y')]
                  - 2 * E_{x~P, y~Q}[k(x,y)]

    Kernel: k(a, b) = exp(-||a - b||^2)  (Gaussian kernel with bandwidth = 1)

    Improvements over the original code:
      - Fully vectorized via matrix operations (no per-dimension loop) -> faster
      - Normalization coefficients computed dynamically from the actual batch size
        (fixes a bug where the hardcoded `b_size` was used instead of the batch size)
      - torch.eye is placed on the same device as the input tensors
    """

    def _gaussian_kernel(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """
        Compute the (n, m) Gaussian kernel matrix from tensors of shape (n, d) and (m, d).
        k(a_i, b_j) = exp(-||a_i - b_j||^2)
        """
        # ||a_i - b_j||^2 = ||a_i||^2 + ||b_j||^2 - 2 a_i . b_j
        a_sq = (a ** 2).sum(dim=1, keepdim=True)               # (n, 1)
        b_sq = (b ** 2).sum(dim=1, keepdim=True)               # (m, 1)
        dist_sq = a_sq + b_sq.t() - 2.0 * torch.mm(a, b.t())  # (n, m)
        return torch.exp(-dist_sq)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        x: samples from the reference distribution  (batch_size, d)
        y: samples from the generated distribution  (batch_size, d)
        """
        n = x.size(0)
        eye = torch.eye(n, device=x.device)

        kxx = self._gaussian_kernel(x, x)   # (n, n)
        kyy = self._gaussian_kernel(y, y)   # (n, n)
        kxy = self._gaussian_kernel(x, y)   # (n, n)

        # Exclude diagonal entries (self-comparisons) for an unbiased estimate
        off_diag = 1.0 - eye
        mmd_sq = (
            (kxx * off_diag).sum() / (n * (n - 1))
            + (kyy * off_diag).sum() / (n * (n - 1))
            - 2.0 * kxy.sum() / (n * n)
        )
        return mmd_sq


# ── Dataset generation ─────────────────────────────────────────────────────────
def make_datasets(n: int, test_size: int, seed: int = 42):
    """
    Generate samples from three Gaussian distributions and split into train/test sets.
    The distributions are ordered start -> middle -> target with increasing means.

    Fix: the original code called train_test_split twice independently, causing
    start and middle to have mismatched indices. Here a single shared index split
    is used to keep all three arrays aligned.
    """
    rng = np.random.default_rng(seed)
    start  = rng.normal(0,  1, (n, S_SIZE)).astype(np.float32)
    middle = rng.normal(3,  1, (n, S_SIZE)).astype(np.float32)
    target = rng.normal(10, 1, (n, S_SIZE)).astype(np.float32)

    # Split all three arrays simultaneously using a shared index
    idx = np.arange(n)
    idx_train, idx_test = train_test_split(idx, test_size=test_size, random_state=seed)

    def to_tensor(arr, idx):
        return torch.from_numpy(arr[idx])

    return {
        "start_train":  to_tensor(start,  idx_train),
        "start_test":   to_tensor(start,  idx_test),
        "middle_train": to_tensor(middle, idx_train),
        "middle_test":  to_tensor(middle, idx_test),
        "target_train": to_tensor(target, idx_train),
        "target_test":  to_tensor(target, idx_test),
    }


# ── Evaluation helper ──────────────────────────────────────────────────────────
def print_stats(label: str, true_samples: torch.Tensor, pred_samples: torch.Tensor):
    """Print mean and standard deviation of true and predicted samples."""
    mu    = pred_samples.mean().item()
    std   = pred_samples.std().item()
    t_mu  = true_samples.mean().item()
    t_std = true_samples.std().item()
    print(f"\n── {label} ──")
    print(f"  True distribution  : mean={t_mu:.3f}, std={t_std:.3f}")
    print(f"  Predicted samples  : mean={mu:.3f},  std={std:.3f}")


# ── Training loop ──────────────────────────────────────────────────────────────
def train(net1: MLP, net2: MLP, datasets: dict) -> dict:
    """
    Train the two transport networks.
        net1: learns the transport  start -> middle
        net2: learns the transport  start -> target  (two-stage)

    Improvements over the original code:
      - zero_grad() is called before backward() (conventional order)
      - DataLoaders are created once outside the loop
      - Three loaders are synchronized with zip() for consistent batch pairing
      - Loss and statistics are logged per epoch
    """
    criterion = MMDLoss()

    loader_start  = torch.utils.data.DataLoader(
        datasets["start_train"],  batch_size=BATCH_SIZE, shuffle=True,  num_workers=2
    )
    loader_middle = torch.utils.data.DataLoader(
        datasets["middle_train"], batch_size=BATCH_SIZE, shuffle=True,  num_workers=2
    )
    loader_target = torch.utils.data.DataLoader(
        datasets["target_train"], batch_size=BATCH_SIZE, shuffle=True,  num_workers=2
    )

    optimizer1 = optim.Adam(net1.parameters(), lr=LR)
    optimizer2 = optim.Adam(net2.parameters(), lr=LR)

    history = {"loss": [], "mu1": [], "std1": [], "mu2": [], "std2": []}

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_loss = 0.0
        n_batches  = 0

        # Synchronize the three loaders to fetch matched batches
        for x, y_ref, z_ref in zip(loader_start, loader_middle, loader_target):
            x     = x.to(device)
            y_ref = y_ref.to(device)
            z_ref = z_ref.to(device)

            # ── Forward pass ────────────────────────
            y_pred = net1(x)   # predicted middle samples
            z_pred = net2(x)   # predicted target samples

            # ── Loss computation ─────────────────────
            # Continuity regularization: penalize large jumps between adjacent distributions
            reg = REG_WEIGHT * (
                torch.mean((y_ref - x) ** 2)
                + torch.mean((z_ref - y_ref) ** 2)
            )
            # MMD loss: match generated samples to reference distributions
            mmd = MMD_WEIGHT * (
                criterion(y_ref, y_pred)
                + criterion(z_ref, z_pred)
            )
            loss = reg + mmd

            # ── Backward pass and parameter update ───
            optimizer1.zero_grad()   # zero_grad before backward (fix)
            optimizer2.zero_grad()
            loss.backward()
            optimizer1.step()
            optimizer2.step()

            # ── Record statistics ────────────────────
            with torch.no_grad():
                mu1  = y_pred.mean().item()
                std1 = y_pred.std().item()
                mu2  = z_pred.mean().item()
                std2 = z_pred.std().item()

            history["mu1"].append(mu1)
            history["std1"].append(std1)
            history["mu2"].append(mu2)
            history["std2"].append(std2)

            epoch_loss += loss.item()
            n_batches  += 1

        avg_loss = epoch_loss / max(n_batches, 1)
        history["loss"].append(avg_loss)

        if epoch % 100 == 0 or epoch == 1:
            print(f"Epoch {epoch:>4d}/{NUM_EPOCHS}  loss={avg_loss:.6f}"
                  f"  mu1={mu1:.3f} std1={std1:.3f}"
                  f"  mu2={mu2:.3f} std2={std2:.3f}")

    return history


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t0 = time.perf_counter()

    print(f"Using device: {device}")

    # Generate datasets
    datasets = make_datasets(N_SAMPLES, TEST_SIZE)

    # Instantiate models and move to device
    net1 = MLP().to(device)
    net2 = MLP().to(device)

    # Train
    history = train(net1, net2, datasets)

    # ── Test evaluation ───────────────────────────────────────────────────────
    net1.eval()
    net2.eval()

    start_test  = datasets["start_test"].to(device)
    middle_test = datasets["middle_test"].to(device)
    target_test = datasets["target_test"].to(device)

    with torch.no_grad():
        pred_middle = net1(start_test)
        pred_target = net2(start_test)

    print_stats("net1: start -> middle", middle_test.cpu(), pred_middle.cpu())
    print_stats("net2: start -> target", target_test.cpu(), pred_target.cpu())

    elapsed = (time.perf_counter() - t0) / 60
    print(f"\nElapsed time: {elapsed:.2f} min")
