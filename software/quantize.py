"""
quantize.py
===========
Phase 2 – Fixed-Point Quantisation (Q8.8 format)
Reads the floating-point weights produced by train_mlp.py and converts them
to 16-bit signed Q8.8 fixed-point representation.

Q8.8 format
-----------
  Total  : 16 bits  (signed two's complement)
  Integer: 8 bits  (including the sign bit)
  Fract  : 8 bits
  Range  : [-128.0, +127.99609375]
  Res.   : 1/256 ≈ 0.00390625

Outputs (written to ../software/weights/):
    weights_fixed.hex   – hex-encoded Q8.8 weights
    biases_fixed.hex    – hex-encoded Q8.8 biases
Also prints accuracy drop before/after quantisation.

Usage:
    python quantize.py
"""

import os
import struct
import numpy as np

# ── Configuration ─────────────────────────────────────────────────────────────
FRAC_BITS   = 8
TOTAL_BITS  = 16
SCALE       = 2 ** FRAC_BITS          # 256
INT_MAX     =  2 ** (TOTAL_BITS - 1) - 1   # 32767
INT_MIN     = -2 ** (TOTAL_BITS - 1)        # -32768

INPUT_SIZE  = 784
HIDDEN_SIZE = 16
OUTPUT_SIZE = 10

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")


# ── Q8.8 conversion helpers ───────────────────────────────────────────────────
def float_to_q88(value: float) -> int:
    """
    Convert a Python float to a 16-bit signed Q8.8 integer.
    Values outside the representable range are saturated.
    """
    scaled = value * SCALE
    quantised = int(round(scaled))
    # Saturate to 16-bit signed range
    return max(INT_MIN, min(INT_MAX, quantised))


def q88_to_float(q: int) -> float:
    """Reconstruct a float from a 16-bit signed Q8.8 integer."""
    # Interpret as signed
    if q >= 2 ** (TOTAL_BITS - 1):
        q -= 2 ** TOTAL_BITS
    return q / SCALE


def quantise_array(arr: np.ndarray) -> np.ndarray:
    """
    Element-wise quantisation: float ndarray → int16 ndarray (Q8.8).
    """
    vfunc = np.vectorize(float_to_q88)
    return vfunc(arr).astype(np.int16)


def dequantise_array(arr: np.ndarray) -> np.ndarray:
    """
    Element-wise dequantisation: int16 ndarray → float64 ndarray.
    """
    return arr.astype(np.float64) / SCALE


def to_hex16(value: int) -> str:
    """Return 4-character uppercase hex string for a 16-bit signed integer."""
    # Convert to unsigned 16-bit representation for hex output
    unsigned = value & 0xFFFF
    return f"{unsigned:04X}"


# ── File parsing ──────────────────────────────────────────────────────────────
def load_float_weights() -> dict:
    """
    Parse weights_float.txt and biases_float.txt.
    Returns dict with keys: 'W0', 'b0', 'W1', 'b1' as float64 ndarrays.
    """
    wpath = os.path.join(WEIGHTS_DIR, "weights_float.txt")
    bpath = os.path.join(WEIGHTS_DIR, "biases_float.txt")

    W0_rows, W1_rows = [], []
    section = None
    with open(wpath) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                if "Layer 0" in line:
                    section = "W0"
                elif "Layer 1" in line:
                    section = "W1"
                continue
            values = [float(v) for v in line.split()]
            if section == "W0":
                W0_rows.append(values)
            elif section == "W1":
                W1_rows.append(values)

    b0_vals, b1_vals = [], []
    section = None
    with open(bpath) as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                if "Layer 0" in line:
                    section = "b0"
                elif "Layer 1" in line:
                    section = "b1"
                continue
            values = [float(v) for v in line.split()]
            if section == "b0":
                b0_vals.extend(values)
            elif section == "b1":
                b1_vals.extend(values)

    return {
        "W0": np.array(W0_rows, dtype=np.float64),   # (16, 784)
        "b0": np.array(b0_vals, dtype=np.float64),   # (16,)
        "W1": np.array(W1_rows, dtype=np.float64),   # (10, 16)
        "b1": np.array(b1_vals, dtype=np.float64),   # (10,)
    }


# ── Saving ────────────────────────────────────────────────────────────────────
def save_hex_file(q_array: np.ndarray, path: str, label: str):
    """
    Write quantised array to a hex file.
    Each 16-bit value occupies one line (4 uppercase hex chars).
    A header comment describes the layout.
    """
    flat = q_array.flatten()
    with open(path, "w") as f:
        f.write(f"// {label}  ({len(flat)} entries, Q8.8, 16-bit signed)\n")
        f.write("// One hex value per line (MSB first, two's complement)\n")
        for val in flat:
            f.write(to_hex16(int(val)) + "\n")
    print(f"  Saved {label} → {path}  ({len(flat)} words)")


# ── Accuracy evaluation (pure NumPy, no PyTorch) ─────────────────────────────
def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def mlp_forward_float(x: np.ndarray, params: dict) -> np.ndarray:
    """Forward pass using floating-point weights.  x : (N, 784)"""
    h = relu(x @ params["W0"].T + params["b0"])   # (N, 16)
    return h @ params["W1"].T + params["b1"]        # (N, 10)


def mlp_forward_quantised(x: np.ndarray, params_q: dict) -> np.ndarray:
    """
    Forward pass using dequantised (reconstructed) weights.
    Simulates what the hardware computes using Q8.8 arithmetic.
    x : (N, 784) float64 in range [0, 1]  → quantised to Q8.8 first
    """
    # Quantise input pixels to Q8.8 then immediately dequantise
    x_q = dequantise_array(quantise_array(x))

    W0_f = dequantise_array(params_q["W0"])
    b0_f = dequantise_array(params_q["b0"])
    W1_f = dequantise_array(params_q["W1"])
    b1_f = dequantise_array(params_q["b1"])

    h = relu(x_q @ W0_f.T + b0_f)
    return h @ W1_f.T + b1_f


def load_mnist_test_subset(n_samples: int = 1000):
    """
    Load a subset of MNIST test images as normalised float64 arrays.
    Falls back to a simple CSV download if torchvision is unavailable.
    Returns (images, labels) where images.shape == (n_samples, 784).
    """
    try:
        import torch
        from torchvision import datasets, transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        data_root = os.path.join(os.path.dirname(__file__), "test_images")
        test_ds = datasets.MNIST(data_root, train=False, download=True, transform=transform)
        images = np.array([test_ds[i][0].numpy().flatten() for i in range(n_samples)])
        labels = np.array([test_ds[i][1] for i in range(n_samples)])
        return images, labels
    except Exception as exc:
        print(f"  [Warning] Could not load MNIST via torchvision: {exc}")
        print("  Accuracy evaluation skipped.")
        return None, None


def compute_accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    preds = logits.argmax(axis=1)
    return 100.0 * (preds == labels).mean()


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print(" Phase 2 – Fixed-Point Quantisation (Q8.8)")
    print("=" * 60)

    # 1. Load floating-point weights
    print("\n[1] Loading floating-point weights …")
    params_f = load_float_weights()
    print(f"  W0 shape: {params_f['W0'].shape}  range [{params_f['W0'].min():.4f}, {params_f['W0'].max():.4f}]")
    print(f"  W1 shape: {params_f['W1'].shape}  range [{params_f['W1'].min():.4f}, {params_f['W1'].max():.4f}]")

    # 2. Quantise
    print("\n[2] Quantising to Q8.8 …")
    params_q = {
        "W0": quantise_array(params_f["W0"]),
        "b0": quantise_array(params_f["b0"]),
        "W1": quantise_array(params_f["W1"]),
        "b1": quantise_array(params_f["b1"]),
    }

    # Print quantisation error statistics
    for key in ("W0", "b0", "W1", "b1"):
        orig    = params_f[key].flatten()
        recon   = dequantise_array(params_q[key]).flatten()
        max_err = np.max(np.abs(orig - recon))
        print(f"  {key}  max quantisation error: {max_err:.6f}  "
              f"(Q8.8 resolution = {1/SCALE:.6f})")

    # 3. Save hex files
    print("\n[3] Saving quantised weights to hex files …")
    weights_hex = np.concatenate([params_q["W0"].flatten(), params_q["W1"].flatten()])
    biases_hex  = np.concatenate([params_q["b0"].flatten(), params_q["b1"].flatten()])

    save_hex_file(weights_hex,
                  os.path.join(WEIGHTS_DIR, "weights_fixed.hex"),
                  "weights (W0 then W1)")
    save_hex_file(biases_hex,
                  os.path.join(WEIGHTS_DIR, "biases_fixed.hex"),
                  "biases  (b0 then b1)")

    # 4. Evaluate accuracy drop
    print("\n[4] Evaluating accuracy drop on 1 000 MNIST test samples …")
    images, labels = load_mnist_test_subset(n_samples=1000)
    if images is not None:
        acc_float = compute_accuracy(mlp_forward_float(images, params_f), labels)
        acc_quant = compute_accuracy(mlp_forward_quantised(images, params_q), labels)
        drop      = acc_float - acc_quant
        print(f"\n  Floating-point accuracy   : {acc_float:.2f}%")
        print(f"  Q8.8 quantised accuracy   : {acc_quant:.2f}%")
        print(f"  Accuracy drop             : {drop:.2f}%")

        # Write a short report
        report_path = os.path.join(os.path.dirname(__file__), "..",
                                   "results", "accuracy_report.md")
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w") as f:
            f.write("# Accuracy Report\n\n")
            f.write("## Fixed-Point Quantisation (Q8.8)\n\n")
            f.write("| Metric | Value |\n|---|---|\n")
            f.write(f"| Format | Q8.8 (16-bit signed) |\n")
            f.write(f"| Scale factor | {SCALE} |\n")
            f.write(f"| Resolution | {1/SCALE:.6f} |\n")
            f.write(f"| Range | [{INT_MIN/SCALE}, {INT_MAX/SCALE:.5f}] |\n")
            f.write(f"| Float accuracy (1k samples) | {acc_float:.2f}% |\n")
            f.write(f"| Q8.8 accuracy  (1k samples) | {acc_quant:.2f}% |\n")
            f.write(f"| Accuracy drop | {drop:.2f}% |\n\n")
            f.write("## Notes\n\n")
            f.write("- All weights, biases, and input pixels are quantised to Q8.8.\n")
            f.write("- Accumulation is performed in 32-bit signed arithmetic in hardware.\n")
            f.write("- ReLU is applied after the hidden layer only.\n")
            f.write("- The output class is chosen by argmax over the 10 output neurons.\n")
        print(f"\n  Accuracy report saved → {os.path.abspath(report_path)}")
    print("\nDone. Run evaluate.py to verify hardware outputs.")


if __name__ == "__main__":
    main()
