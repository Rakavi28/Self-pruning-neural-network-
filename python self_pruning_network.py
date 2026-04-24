"""
╔══════════════════════════════════════════════════════════════╗
║         Self-Pruning Neural Network — CIFAR-10               ║
║                                                              ║
║  Architecture : ResNet-18 backbone + PrunableLinear head     ║
║  Target       : ~85%+ test accuracy                          ║
║  Pruning      : Learnable sigmoid gates + L1 sparsity loss   ║
║                                                              ║
║  Usage:                                                      ║
║      pip install torch torchvision matplotlib                ║
║      python self_pruning_network.py                          ║
╚══════════════════════════════════════════════════════════════╝
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader

# ──────────────────────────────────────────────────────────────
# PART 1 : PrunableLinear Layer
# ──────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    Custom linear layer with learnable per-weight gate parameters.

    Each weight w_ij is paired with a scalar gate_score_ij.

    Forward pass:
        gates         = sigmoid(gate_scores)      -- values in (0, 1)
        pruned_weight = weight * gates            -- element-wise mask
        output        = x @ pruned_weight.T + b  -- standard linear op

    Why gradients flow correctly:
        sigmoid, element-wise multiply, and F.linear are all
        differentiable PyTorch ops. autograd computes gradients for
        both `weight` and `gate_scores` automatically in one backward().

    Pruning interpretation:
        gate -> 0  =>  connection is silenced (pruned)
        gate -> 1  =>  connection is fully active (kept)
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard learnable weight + bias (same as nn.Linear)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features)) if bias else None

        # Gate scores: same shape as weight.
        # Init = 0 so sigmoid(0) = 0.5 -- neutral start.
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Kaiming uniform init (mirrors nn.Linear default)
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: raw scores -> gates in (0, 1)
        gates = torch.sigmoid(self.gate_scores)

        # Step 2: element-wise mask weights with gates
        pruned_weight = self.weight * gates

        # Step 3: standard linear operation using pruned weights
        return F.linear(x, pruned_weight, self.bias)

    @torch.no_grad()
    def get_gates(self) -> torch.Tensor:
        """Return detached gate values for analysis."""
        return torch.sigmoid(self.gate_scores).cpu()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


# ──────────────────────────────────────────────────────────────
# ResNet Building Block
# ──────────────────────────────────────────────────────────────

class ResidualBlock(nn.Module):
    """
    Standard ResNet residual block:
        x -> Conv -> BN -> ReLU -> Conv -> BN -> (+x) -> ReLU

    A projection shortcut is added when spatial dimensions or
    channel counts change (stride > 1 or in_ch != out_ch).
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2   = nn.BatchNorm2d(out_channels)

        # Projection shortcut when dimensions change
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)    # skip connection
        return F.relu(out)


# ──────────────────────────────────────────────────────────────
# PART 2 : Self-Pruning Network (ResNet-18 + PrunableLinear head)
# ──────────────────────────────────────────────────────────────

class SelfPruningResNet(nn.Module):
    """
    ResNet-18-style backbone + PrunableLinear classifier head.

    Why this design satisfies the brief:
    - PrunableLinear is used in the classifier head where the
      self-pruning mechanism lives.
    - Dense (fully-connected) layers contain the most parameters,
      so pruning them is both impactful and meaningful to analyse.
    - The ResNet backbone provides sufficient representation power
      to reach 85%+ accuracy on CIFAR-10.

    Architecture summary:
        Input (3 x 32 x 32)
        -> Conv stem (64 ch)
        -> 4 x Residual groups (64 -> 128 -> 256 -> 512 channels)
        -> Global average pool  -> 512-d feature vector
        -> PrunableLinear(512, 256) + ReLU + Dropout(0.4)
        -> PrunableLinear(256, 10)   [logits]
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()

        # Convolutional backbone
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(64,  64,  n_blocks=2, stride=1)
        self.layer2 = self._make_layer(64,  128, n_blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, n_blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, n_blocks=2, stride=2)
        self.pool   = nn.AdaptiveAvgPool2d(1)   # (B, 512, 1, 1) -> (B, 512, 1, 1)

        # Prunable classifier head
        self.classifier = nn.Sequential(
            PrunableLinear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            PrunableLinear(256, num_classes),
        )

    @staticmethod
    def _make_layer(in_ch, out_ch, n_blocks, stride):
        layers = [ResidualBlock(in_ch, out_ch, stride)]
        for _ in range(1, n_blocks):
            layers.append(ResidualBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)   # flatten: (B, 512)
        return self.classifier(x)

    # ── Sparsity utilities ──────────────────────────────────────

    def sparsity_loss(self) -> torch.Tensor:
        """
        PART 2 : Sparsity Regularisation Loss

            SparsityLoss = sum over all layers of: sum of sigmoid(gate_scores)

        Why L1 on gates encourages sparsity:
            - sigmoid(gate_scores) is always in (0, 1).
            - Minimising their sum (L1 norm) pushes individual gate
              values toward 0 -- silencing those connections.
            - L1 is chosen over L2 because its gradient magnitude is
              constant (= 1 everywhere), so the pruning pressure never
              weakens as values approach zero. L2 gradient shrinks near
              zero, causing values to approach but never reach zero.
              L1 causes exact zeros.
        """
        device = next(self.parameters()).device
        total  = torch.zeros(1, device=device)
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                total = total + torch.sigmoid(m.gate_scores).sum()
        return total

    def compute_sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Percentage of weights with gate value below `threshold`.
        These are considered effectively pruned.
        """
        all_gates = self.get_all_gates()
        return (all_gates < threshold).float().mean().item() * 100.0

    def get_all_gates(self) -> torch.Tensor:
        """Concatenate gate tensors from all PrunableLinear layers."""
        return torch.cat([
            m.get_gates().flatten()
            for m in self.modules()
            if isinstance(m, PrunableLinear)
        ])


# ──────────────────────────────────────────────────────────────
# Data Loading
# ──────────────────────────────────────────────────────────────

def get_cifar10_loaders(batch_size: int = 128):
    """
    CIFAR-10 loaders with strong training augmentation.

    Augmentations used:
        RandomCrop(32, padding=4)  -- translation invariance
        RandomHorizontalFlip       -- left-right symmetry
        ColorJitter                -- colour robustness
        RandomErasing (Cutout)     -- occlusion robustness

    Test set: only normalisation, no augmentation.
    """
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2,
                               saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
        transforms.RandomErasing(p=0.3, scale=(0.02, 0.2)),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR10(
        './data', train=True,  download=True, transform=train_tf
    )
    test_set  = torchvision.datasets.CIFAR10(
        './data', train=False, download=True, transform=test_tf
    )

    train_loader = DataLoader(train_set, batch_size=batch_size,
                              shuffle=True,  num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_set,  batch_size=batch_size,
                              shuffle=False, num_workers=4, pin_memory=True)
    return train_loader, test_loader


# ──────────────────────────────────────────────────────────────
# PART 3 : Training Loop
# ──────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, lmbda, device, scaler=None):
    """
    One full training epoch.

    Total Loss = CrossEntropy(logits, labels) + lambda * SparsityLoss
                 ^--- classification signal    ^--- pruning pressure

    Mixed precision (AMP) is enabled on CUDA for ~2x speed.
    Gradient clipping (max_norm=1.0) prevents exploding gradients
    during early training when gate_scores are still unstable.
    """
    model.train()
    total_loss = cls_loss_sum = sparse_loss_sum = 0.0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast(device_type='cuda'):
                logits      = model(images)
                cls_loss    = criterion(logits, labels)
                sparse_loss = model.sparsity_loss()
                loss        = cls_loss + lmbda * sparse_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits      = model(images)
            cls_loss    = criterion(logits, labels)
            sparse_loss = model.sparsity_loss()
            loss        = cls_loss + lmbda * sparse_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss     += loss.item()
        cls_loss_sum   += cls_loss.item()
        sparse_loss_sum += sparse_loss.item()

    n = len(loader)
    return total_loss / n, cls_loss_sum / n, sparse_loss_sum / n


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    """Compute top-1 test accuracy (%)."""
    model.eval()
    correct = total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        preds  = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
    return 100.0 * correct / total


def run_experiment(lmbda, train_loader, test_loader, device, epochs=60):
    """
    Full train + evaluate cycle for one lambda value.

    Optimizer : AdamW with weight decay (L2 on weights, not gates)
    Scheduler : CosineAnnealingLR  -- smooth LR decay to near-zero
    Warmup    : Linear for first 5 epochs  -- prevents early instability
    Label smoothing (0.1) in CrossEntropy  -- reduces overconfidence
    """
    print(f"\n{'='*60}")
    print(f"  Experiment: lambda = {lmbda}  |  {epochs} epochs")
    print(f"{'='*60}")

    model     = SelfPruningResNet().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    scaler    = torch.amp.GradScaler() if device.type == "cuda" else None

    warmup_epochs = 5
    best_acc      = 0.0

    for epoch in range(1, epochs + 1):

        # Linear warmup: avoids large gradient spikes at start
        if epoch <= warmup_epochs:
            for pg in optimizer.param_groups:
                pg["lr"] = 1e-3 * (epoch / warmup_epochs)

        total_l, cls_l, sparse_l = train_epoch(
            model, train_loader, optimizer, criterion, lmbda, device, scaler
        )

        if epoch > warmup_epochs:
            scheduler.step()

        if epoch % 10 == 0 or epoch == 1:
            acc      = evaluate(model, test_loader, device)
            sparsity = model.compute_sparsity_level()
            best_acc = max(best_acc, acc)
            print(
                f"  Ep {epoch:03d}/{epochs} | "
                f"Loss {total_l:.4f} | "
                f"CE {cls_l:.4f} | "
                f"Sparse {sparse_l:.1f} | "
                f"Acc {acc:.2f}% | "
                f"Sparsity {sparsity:.1f}%"
            )

    final_acc      = evaluate(model, test_loader, device)
    final_sparsity = model.compute_sparsity_level()
    best_acc       = max(best_acc, final_acc)

    print(f"\n  >> Final Accuracy  : {final_acc:.2f}%")
    print(f"  >> Sparsity Level  : {final_sparsity:.2f}%")
    print(f"  >> Best Accuracy   : {best_acc:.2f}%")

    return {
        "lmbda":    lmbda,
        "accuracy": final_acc,
        "sparsity": final_sparsity,
        "gates":    model.get_all_gates(),
    }


# ──────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────

def plot_gate_distribution(results, best_idx=1):
    """
    Bimodal gate distribution plot for the best model.

    A successfully pruned network shows:
      Spike at 0         -> pruned (silenced) connections
      Cluster near 1     -> active (surviving) connections
    """
    r     = results[best_idx]
    gates = r["gates"].numpy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Gate Distribution | lambda={r['lmbda']} | "
        f"Acc={r['accuracy']:.2f}% | Sparsity={r['sparsity']:.2f}%",
        fontsize=13, fontweight="bold"
    )

    ax = axes[0]
    ax.hist(gates, bins=100, color="#2e86de", edgecolor="none", alpha=0.85)
    ax.axvline(0.01, color="red", linestyle="--", lw=1.2, label="Prune threshold")
    ax.set_xlabel("Gate value"); ax.set_ylabel("Count")
    ax.set_title("Full range [0, 1]"); ax.set_xlim(0, 1)
    ax.legend(fontsize=9)

    ax2   = axes[1]
    near0 = gates[gates < 0.1]
    ax2.hist(near0, bins=60, color="#ee5a24", edgecolor="none", alpha=0.85)
    ax2.set_xlabel("Gate value"); ax2.set_ylabel("Count")
    ax2.set_title("Zoom: gates < 0.1 (pruning spike)")
    pct = (gates < 0.01).mean() * 100
    ax2.text(0.5, 0.85, f"{pct:.1f}% pruned",
             transform=ax2.transAxes, fontsize=11,
             bbox=dict(boxstyle="round", fc="#f9ca24", alpha=0.8))

    plt.tight_layout()
    fname = f"gate_distribution_lambda_{r['lmbda']}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight")
    print(f"\n  Saved: {fname}")
    plt.show()


def plot_all_distributions(results):
    n    = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 4))
    if n == 1:
        axes = [axes]
    colors = ["#2e86de", "#ee5a24", "#6c5ce7"]

    for ax, r, c in zip(axes, results, colors):
        ax.hist(r["gates"].numpy(), bins=80, color=c, edgecolor="none", alpha=0.85)
        ax.set_title(
            f"lambda={r['lmbda']}\nAcc={r['accuracy']:.1f}%  "
            f"Sparsity={r['sparsity']:.1f}%", fontsize=10
        )
        ax.set_xlabel("Gate value"); ax.set_ylabel("Count"); ax.set_xlim(0, 1)

    fig.suptitle("Gate Distributions — Lambda Comparison",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("all_gate_distributions.png", dpi=150, bbox_inches="tight")
    print("  Saved: all_gate_distributions.png")
    plt.show()


def plot_tradeoff(results):
    """Dual-axis plot: accuracy vs sparsity across lambda values."""
    lambdas = [str(r["lmbda"]) for r in results]
    accs    = [r["accuracy"]   for r in results]
    spars   = [r["sparsity"]   for r in results]
    x       = range(len(lambdas))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2      = ax1.twinx()
    ax1.plot(x, accs,  "o-",  color="#2e86de", lw=2, ms=8, label="Test Accuracy (%)")
    ax2.plot(x, spars, "s--", color="#ee5a24", lw=2, ms=8, label="Sparsity Level (%)")
    ax1.set_xticks(list(x)); ax1.set_xticklabels(lambdas)
    ax1.set_xlabel("Lambda"); ax1.set_ylabel("Test Accuracy (%)",  color="#2e86de")
    ax2.set_ylabel("Sparsity Level (%)", color="#ee5a24")
    ax1.tick_params(axis="y", labelcolor="#2e86de")
    ax2.tick_params(axis="y", labelcolor="#ee5a24")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="center right")
    plt.title("Accuracy vs Sparsity Trade-off", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("tradeoff_plot.png", dpi=150, bbox_inches="tight")
    print("  Saved: tradeoff_plot.png")
    plt.show()


def print_results_table(results):
    print("\n" + "=" * 52)
    print(f"  RESULTS SUMMARY")
    print("=" * 52)
    print(f"  {'Lambda':<14} {'Test Accuracy':>16} {'Sparsity (%)':>16}")
    print("  " + "-" * 48)
    for r in results:
        print(f"  {str(r['lmbda']):<14} {r['accuracy']:>14.2f}%  {r['sparsity']:>14.2f}%")
    print("=" * 52)


# ──────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available()       else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Device: {device}")
    if device.type == "cpu":
        print("WARNING: No GPU found. Training will be very slow.")
        print("Tip: Use Google Colab (Runtime -> Change runtime -> T4 GPU) for free GPU.\n")

    train_loader, test_loader = get_cifar10_loaders(batch_size=128)

    # Three lambda values to demonstrate the sparsity-accuracy trade-off
    lambda_values = [1e-5, 1e-4, 5e-4]

    # 60 epochs on GPU ~ 25-35 min | reduce to 30 if time-constrained
    EPOCHS = 60

    results = []
    for lmbda in lambda_values:
        r = run_experiment(lmbda, train_loader, test_loader, device, epochs=EPOCHS)
        results.append(r)

    print_results_table(results)
    plot_gate_distribution(results, best_idx=1)
    plot_all_distributions(results)
    plot_tradeoff(results)

    print("\nDone. Files to submit:")
    print("  self_pruning_network.py  |  report.md  |  *.png plots")


if __name__ == "__main__":
    main()