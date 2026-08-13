"""
train_mlp.py
============
Phase 1 – Software Training
Trains a two-layer MLP on the MNIST dataset and extracts / saves the
trained weights and biases for later quantisation.

Architecture: 784 → 16 → 10
  - Hidden layer : Linear + ReLU
  - Output layer : Linear  (raw logits, softmax applied at inference)

Usage:
    python train_mlp.py
Outputs (written to ../software/weights/):
    weights_float.txt   – human-readable floating-point weights  (layer0 then layer1)
    biases_float.txt    – human-readable floating-point biases   (layer0 then layer1)
    model_state.pth     – PyTorch checkpoint for later loading
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── Hyper-parameters ─────────────────────────────────────────────────────────
INPUT_SIZE   = 784      # 28 × 28 flattened MNIST pixels
HIDDEN_SIZE  = 16       # number of hidden neurons (small → fits FPGA ROM)
OUTPUT_SIZE  = 10       # digits 0-9
BATCH_SIZE   = 256
EPOCHS       = 20
LEARNING_RATE = 1e-3

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(WEIGHTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR,  exist_ok=True)


# ── Model definition ─────────────────────────────────────────────────────────
class MLP(nn.Module):
    """
    Simple two-layer MLP for MNIST digit classification.

    Layer 0 (hidden) : Linear(784, 16) + ReLU
    Layer 1 (output) : Linear(16, 10)  + (softmax at inference)
    """

    def __init__(self, input_size: int = 784,
                 hidden_size: int = 16,
                 output_size: int = 10):
        super().__init__()
        self.hidden = nn.Linear(input_size, hidden_size, bias=True)
        self.relu   = nn.ReLU()
        self.output = nn.Linear(hidden_size, output_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)   # flatten 28×28 → 784
        x = self.relu(self.hidden(x))
        return self.output(x)


# ── Data loading ─────────────────────────────────────────────────────────────
def get_dataloaders():
    """Return (train_loader, test_loader) for MNIST."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),   # MNIST mean/std
    ])
    data_root = os.path.join(os.path.dirname(__file__), "test_images")
    train_ds = datasets.MNIST(data_root, train=True,  download=True, transform=transform)
    test_ds  = datasets.MNIST(data_root, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    return train_loader, test_loader


# ── Training ─────────────────────────────────────────────────────────────────
def train(model: nn.Module, loader: DataLoader,
          optimizer: optim.Optimizer, criterion: nn.Module,
          device: torch.device) -> float:
    """Run one full training epoch and return average loss."""
    model.train()
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model: nn.Module, loader: DataLoader,
             device: torch.device) -> float:
    """Return top-1 accuracy on *loader* (0.0 – 100.0 %)."""
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
    return 100.0 * correct / len(loader.dataset)


# ── Weight extraction ─────────────────────────────────────────────────────────
def save_weights_float(model: nn.Module):
    """
    Write floating-point weights and biases to text files.

    File layout (weights_float.txt):
        Line 0             : '# Layer 0 weights  shape (16, 784)'
        Lines 1 .. 16      : 784 space-separated floats per row   (W0)
        Line 17            : '# Layer 1 weights  shape (10, 16)'
        Lines 18 .. 27     : 16 space-separated floats per row    (W1)

    File layout (biases_float.txt):
        Line 0             : '# Layer 0 biases  shape (16,)'
        Line 1             : 16 space-separated floats             (b0)
        Line 2             : '# Layer 1 biases  shape (10,)'
        Line 3             : 10 space-separated floats             (b1)
    """
    W0 = model.hidden.weight.detach().cpu().numpy()   # (16, 784)
    b0 = model.hidden.bias.detach().cpu().numpy()     # (16,)
    W1 = model.output.weight.detach().cpu().numpy()   # (10, 16)
    b1 = model.output.bias.detach().cpu().numpy()     # (10,)

    # ── weights_float.txt ────────────────────────────────────────────────────
    wpath = os.path.join(WEIGHTS_DIR, "weights_float.txt")
    with open(wpath, "w") as f:
        f.write(f"# Layer 0 weights  shape {W0.shape}\n")
        for row in W0:
            f.write(" ".join(f"{v:.10f}" for v in row) + "\n")
        f.write(f"# Layer 1 weights  shape {W1.shape}\n")
        for row in W1:
            f.write(" ".join(f"{v:.10f}" for v in row) + "\n")
    print(f"  Saved floating-point weights → {wpath}")

    # ── biases_float.txt ─────────────────────────────────────────────────────
    bpath = os.path.join(WEIGHTS_DIR, "biases_float.txt")
    with open(bpath, "w") as f:
        f.write(f"# Layer 0 biases  shape {b0.shape}\n")
        f.write(" ".join(f"{v:.10f}" for v in b0) + "\n")
        f.write(f"# Layer 1 biases  shape {b1.shape}\n")
        f.write(" ".join(f"{v:.10f}" for v in b1) + "\n")
    print(f"  Saved floating-point biases  → {bpath}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device : {device}")

    train_loader, test_loader = get_dataloaders()

    model     = MLP(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.5)

    print(f"\nMLP architecture: {INPUT_SIZE} → {HIDDEN_SIZE} → {OUTPUT_SIZE}")
    print(f"Training for {EPOCHS} epochs …\n")

    best_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        avg_loss = train(model, train_loader, optimizer, criterion, device)
        acc      = evaluate(model, test_loader, device)
        scheduler.step()
        print(f"Epoch {epoch:3d}/{EPOCHS}  loss={avg_loss:.4f}  test_acc={acc:.2f}%")
        if acc > best_acc:
            best_acc = acc
            ckpt = os.path.join(MODELS_DIR, "model_state.pth")
            torch.save(model.state_dict(), ckpt)

    print(f"\nBest test accuracy : {best_acc:.2f}%")
    print("Loading best checkpoint …")
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "model_state.pth"),
                                     map_location=device))

    print("\nSaving floating-point weights …")
    save_weights_float(model)
    print("\nDone. Run quantize.py next.")


if __name__ == "__main__":
    main()
