"""
Shared model definitions and training utilities, used by train.py,
sample_complexity.py, and v_information.py. Consolidated here to avoid
three slightly-different training loops scattered across scripts.

Model hierarchy (increasing capacity/inductive bias), used throughout the
project as the "observer" whose sample complexity / V-information we
measure for a given feature (shape or background family):

  - linear    : logistic regression on downsampled raw pixels (convex,
                solved via sklearn's L-BFGS -- see `logreg_test_bits`).
  - mlp       : one hidden layer on downsampled raw pixels, no spatial
                structure/translation invariance.
  - local_cnn : a conv net that only ever sees a small, fixed central
                patch of the image -- structurally unable to aggregate
                evidence across the whole canvas.
  - full_cnn  : SmallCNN, 3 conv+pool blocks with a global receptive field
                via its final flatten + fully connected layer. This is the
                main architecture used throughout train.py/sample_complexity.py.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

IMG_SIZE = 64

# 64x64x3 raw pixels is a severely underdetermined regime for the
# pixel-based probes (linear/mlp) given only a few hundred examples per
# class: logistic regression becomes extremely slow to fit and massively
# overfits unregularized (verified empirically -- raw pixels gave
# worse-than-chance validation loss). Downsampling is a deliberate,
# explicit part of "bounded computation" for these two probes.
DOWNSAMPLE_FACTOR = 4  # 64x64 -> 16x16
LOGREG_C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


# --------------------------------------------------------------------------
# Model hierarchy
# --------------------------------------------------------------------------
class SmallCNN(nn.Module):
    """full_cnn: global receptive field via flatten + FC."""
    def __init__(self, n_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 64->32
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 32->16
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16->8
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 64), nn.ReLU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class MLPProbe(nn.Module):
    """mlp: one hidden layer, no spatial structure, downsampled input."""
    def __init__(self, n_classes, img_size=IMG_SIZE, hidden=128,
                 factor=DOWNSAMPLE_FACTOR):
        super().__init__()
        self.factor = factor
        small = img_size // factor
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * small * small, hidden), nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        x = F.avg_pool2d(x, self.factor)
        return self.net(x)


class LocalCNN(nn.Module):
    """local_cnn: only ever sees a small, fixed, central patch of the
    image -- structurally incapable of aggregating evidence globally
    (e.g. cannot count blobs scattered over the full canvas)."""
    def __init__(self, n_classes, patch=16):
        super().__init__()
        self.patch = patch
        self.conv = nn.Conv2d(3, 16, kernel_size=5)
        self.fc = nn.Linear(16, n_classes)

    def forward(self, x):
        size = x.shape[-1]
        c0 = (size - self.patch) // 2
        patch = x[:, :, c0:c0 + self.patch, c0:c0 + self.patch]
        feat = F.relu(self.conv(patch))
        feat = feat.mean(dim=[2, 3])
        return self.fc(feat)


# "linear" is handled separately via the convex sklearn solver path
# (logreg_test_bits below), not through this torch-model factory dict.
MODEL_FACTORIES = {
    "mlp": lambda n_classes=3: MLPProbe(n_classes),
    "local_cnn": lambda n_classes=3: LocalCNN(n_classes),
    "full_cnn": lambda n_classes=3: SmallCNN(n_classes=n_classes),
}
ALL_MODELS = ["linear"] + list(MODEL_FACTORIES)


def normalize(x):
    """[0, 1] -> [-1, 1]. Better-conditioned input for gradient-based
    optimization of the torch models."""
    return (x - 0.5) / 0.5


# --------------------------------------------------------------------------
# Shared training / evaluation utilities
# --------------------------------------------------------------------------
def accuracy(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = normalize(x.to(device)), y.to(device)
            pred = model(x).argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.numel()
    return correct / total


def avg_loss_nats(model, loader, device):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = normalize(x.to(device)), y.to(device)
            total += F.cross_entropy(model(x), y, reduction="sum").item()
            n += y.numel()
    return total / n


def bits_per_example(model, loader, device):
    """H_V(Y) or H_V(Y|X): test-set cross-entropy in bits/example."""
    return avg_loss_nats(model, loader, device) / math.log(2)


def train_fixed_epochs(model, train_loader, device, epochs, lr=1e-3):
    """Simple fixed-epoch training loop, no early stopping (used when no
    validation split is available, e.g. train.py's D_p datasets and
    sample_complexity.py's per-N sweeps)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = normalize(x.to(device)), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
    return model


def train_until_converged(model, train_loader, val_loader, device,
                           max_epochs=60, patience=8, lr=1e-3):
    """Early-stopping training loop: stop once val loss stops improving,
    restore the best-val-loss weights. Used whenever a validation split is
    available (v_information.py), so H_V(Y|X) reflects the family's best
    achievable loss rather than an arbitrary fixed epoch count."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state, stale = float("inf"), None, 0

    for _ in range(max_epochs):
        model.train()
        for x, y in train_loader:
            x, y = normalize(x.to(device)), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()

        val_loss = avg_loss_nats(model, val_loader, device)
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# --------------------------------------------------------------------------
# Convex solver path for "linear" (L-BFGS logistic regression on
# downsampled pixels, regularization strength selected on a validation split)
# --------------------------------------------------------------------------
def _downsample_to_numpy(ds, factor=DOWNSAMPLE_FACTOR):
    x, y = ds.tensors
    n, c, h, w = x.shape
    x = x.reshape(n, c, h // factor, factor, w // factor, factor).mean(dim=(3, 5))
    return x.numpy().reshape(n, -1), y.numpy()


def logreg_test_bits(train_ds, val_ds, test_ds, C_grid=LOGREG_C_GRID):
    Xtr, ytr = _downsample_to_numpy(train_ds)
    Xval, yval = _downsample_to_numpy(val_ds)
    Xtest, ytest = _downsample_to_numpy(test_ds)
    labels = sorted(set(ytr.tolist()) | set(yval.tolist()) | set(ytest.tolist()))

    best_val_loss, best_clf = float("inf"), None
    for C in C_grid:
        clf = LogisticRegression(solver="lbfgs", max_iter=2000, C=C)
        clf.fit(Xtr, ytr)
        val_loss = log_loss(yval, clf.predict_proba(Xval), labels=labels)
        if val_loss < best_val_loss:
            best_val_loss, best_clf = val_loss, clf

    test_loss_nats = log_loss(ytest, best_clf.predict_proba(Xtest), labels=labels)
    return test_loss_nats / math.log(2)
