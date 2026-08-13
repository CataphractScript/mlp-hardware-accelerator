"""
evaluate.py
===========
Phase 4 – Cross-Validation: Python vs. Hardware
Reads the hardware output file (produced by the VHDL testbench) and compares
it with the Python (Q8.8 dequantised) predictions, printing a detailed
comparison report.

Expected hardware output format (hardware_output.txt):
    Each line: <image_index> <predicted_class>
    Example:
        0 7
        1 2
        2 1
        ...

Usage:
    python evaluate.py [--hw-output hw_output.txt] [--n-samples 100]
"""

import os
import argparse
import numpy as np

FRAC_BITS   = 8
SCALE       = 2 ** FRAC_BITS
HIDDEN_SIZE = 16
OUTPUT_SIZE = 10
INPUT_SIZE  = 784

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


# ── Helpers ───────────────────────────────────────────────────────────────────
def relu(x):
    return np.maximum(0.0, x)


def q88_to_float(arr):
    return arr.astype(np.float64) / SCALE


def float_to_q88(arr):
    """Saturating Q8.8 quantisation."""
    scaled = np.round(arr * SCALE).astype(np.int64)
    scaled = np.clip(scaled, -(2**15), 2**15 - 1)
    return scaled.astype(np.int16)


def load_hex_file(path: str) -> np.ndarray:
    """Read a .hex weight file into an int16 numpy array."""
    values = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("//") or line == "":
                continue
            val = int(line, 16)
            # Convert unsigned 16-bit to signed
            if val >= 0x8000:
                val -= 0x10000
            values.append(val)
    return np.array(values, dtype=np.int16)


def load_weights_quantised():
    """
    Load quantised weights from hex files.
    Returns dict: W0 (16,784), b0 (16,), W1 (10,16), b1 (10,)  all int16.
    """
    w_all = load_hex_file(os.path.join(WEIGHTS_DIR, "weights_fixed.hex"))
    b_all = load_hex_file(os.path.join(WEIGHTS_DIR, "biases_fixed.hex"))

    n_w0 = HIDDEN_SIZE * INPUT_SIZE   # 16 × 784 = 12544
    n_w1 = OUTPUT_SIZE * HIDDEN_SIZE  # 10 × 16  = 160
    n_b0 = HIDDEN_SIZE                # 16
    n_b1 = OUTPUT_SIZE                # 10

    W0 = w_all[:n_w0].reshape(HIDDEN_SIZE, INPUT_SIZE)
    W1 = w_all[n_w0:n_w0 + n_w1].reshape(OUTPUT_SIZE, HIDDEN_SIZE)
    b0 = b_all[:n_b0]
    b1 = b_all[n_b0:n_b0 + n_b1]
    return {"W0": W0, "b0": b0, "W1": W1, "b1": b1}


def mlp_forward_q88(x_float: np.ndarray, params_q: dict) -> np.ndarray:
    """
    Simulate the Q8.8 hardware MLP forward pass in Python.
    x_float : (N, 784) normalised float (same pre-processing as training)
    Returns  : (N,) predicted class indices (argmax over output logits)
    """
    # Quantise input
    x_q = float_to_q88(x_float)

    W0_f = q88_to_float(params_q["W0"])
    b0_f = q88_to_float(params_q["b0"])
    W1_f = q88_to_float(params_q["W1"])
    b1_f = q88_to_float(params_q["b1"])

    h = relu(q88_to_float(x_q) @ W0_f.T + b0_f)   # (N, 16)
    out = h @ W1_f.T + b1_f                          # (N, 10)
    return out.argmax(axis=1)


def load_mnist_test(n_samples: int):
    """Return (images (N,784) float, labels (N,) int)."""
    try:
        import torch
        from torchvision import datasets, transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        data_root = os.path.join(os.path.dirname(__file__), "test_images")
        test_ds = datasets.MNIST(data_root, train=False, download=True,
                                 transform=transform)
        n = min(n_samples, len(test_ds))
        images = np.array([test_ds[i][0].numpy().flatten() for i in range(n)])
        labels = np.array([test_ds[i][1] for i in range(n)])
        return images, labels
    except ImportError:
        print("[Error] torchvision not installed. Cannot load MNIST.")
        return None, None


def load_hardware_output(path: str) -> dict:
    """
    Parse the hardware output file.
    Returns dict: {image_index: predicted_class, ...}
    """
    results = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "" or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                results[int(parts[0])] = int(parts[1])
    return results


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Hardware vs Python evaluation")
    parser.add_argument("--hw-output", default=None,
                        help="Path to hardware output text file (optional)")
    parser.add_argument("--n-samples", type=int, default=100,
                        help="Number of MNIST test samples to evaluate")
    args = parser.parse_args()

    print("=" * 60)
    print(" Hardware vs Python MLP Evaluation")
    print("=" * 60)

    # 1. Load quantised weights
    print("\n[1] Loading Q8.8 weights from hex files …")
    params_q = load_weights_quantised()
    print(f"  W0: {params_q['W0'].shape}  W1: {params_q['W1'].shape}")

    # 2. Run Python (simulated hardware) inference
    print(f"\n[2] Running Python Q8.8 inference on {args.n_samples} samples …")
    images, labels = load_mnist_test(args.n_samples)
    if images is None:
        return

    py_preds = mlp_forward_q88(images, params_q)
    py_acc   = 100.0 * (py_preds == labels).mean()
    print(f"  Python Q8.8 accuracy: {py_acc:.2f}%")

    # 3. Compare with hardware output (if provided)
    if args.hw_output and os.path.exists(args.hw_output):
        print(f"\n[3] Comparing with hardware output: {args.hw_output}")
        hw_results = load_hardware_output(args.hw_output)
        matches  = 0
        mismatches = []
        for idx, hw_pred in sorted(hw_results.items()):
            if idx >= len(py_preds):
                continue
            py_pred = py_preds[idx]
            if hw_pred == py_pred:
                matches += 1
            else:
                mismatches.append((idx, py_pred, hw_pred, labels[idx]))

        total = len(hw_results)
        match_pct = 100.0 * matches / total if total else 0.0
        print(f"  Matched: {matches}/{total}  ({match_pct:.2f}%)")

        if mismatches:
            print(f"\n  Mismatches ({len(mismatches)}):")
            print(f"  {'Index':>6}  {'Python':>6}  {'HW':>4}  {'Truth':>5}")
            for idx, py, hw, gt in mismatches[:20]:   # show up to 20
                print(f"  {idx:>6}  {py:>6}  {hw:>4}  {gt:>5}")
        else:
            print("  ✓ All predictions match between Python and hardware!")
    else:
        print("\n[3] No hardware output file provided — skipping comparison.")
        print("    Run the VHDL testbench and pass the output with --hw-output.")

    # 4. Per-class accuracy breakdown
    print("\n[4] Per-class accuracy (Python Q8.8):")
    print(f"  {'Digit':>5}  {'Correct':>7}  {'Total':>5}  {'Acc':>6}")
    for cls in range(10):
        mask  = (labels == cls)
        total = mask.sum()
        corr  = (py_preds[mask] == labels[mask]).sum()
        print(f"  {cls:>5}  {corr:>7}  {total:>5}  {100*corr/total if total else 0:.1f}%")


if __name__ == "__main__":
    main()
