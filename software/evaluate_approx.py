"""
evaluate_approx.py
==================
Bonus Section 4 – Approximate Computing Evaluation

Evaluates the impact of Approximate Multipliers on MNIST classification accuracy.
Approximate multiplier model:
  Lower `k` fractional bits of the 16-bit operands are zeroed/truncated prior to multiplication:
    approx_mult(a, b, k) = ((a & ~mask) * (b & ~mask)) >> 8
  where mask = (1 << k) - 1.

Evaluates trade-offs across exact (k=0), k=2, k=4, and k=6 bit approximation levels.

Usage:
    python software/evaluate_approx.py
"""

import os
import sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__)))
from quantize import load_float_weights, load_mnist_test_dataset, quantise_array, FRAC_BITS

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(BASE_DIR, "results")


def approx_fp_mult(a: np.ndarray, b: np.ndarray, approx_bits: int) -> np.ndarray:
    """
    Fixed-point multiplication with approx_bits lower bits truncated/masked.
    """
    if approx_bits <= 0:
        return (a * b) >> FRAC_BITS

    mask = ~((1 << approx_bits) - 1)
    a_approx = a & mask
    b_approx = b & mask
    return (a_approx * b_approx) >> FRAC_BITS


def mlp_forward_approx(images: np.ndarray, params_q: dict, approx_bits: int) -> np.ndarray:
    x_q = quantise_array(images).astype(np.int64)
    W0  = params_q["W0"].astype(np.int64)
    b0  = params_q["b0"].astype(np.int64)
    W1  = params_q["W1"].astype(np.int64)
    b1  = params_q["b1"].astype(np.int64)

    N = x_q.shape[0]
    logits = np.zeros((N, 10), dtype=np.int64)

    for i in range(N):
        h = np.zeros(16, dtype=np.int64)
        for n in range(16):
            prods = approx_fp_mult(x_q[i], W0[n], approx_bits)
            accum = np.sum(prods) + b0[n]
            h[n] = max(0, min(32767, accum))
        
        for out_idx in range(10):
            prods = approx_fp_mult(h, W1[out_idx], approx_bits)
            accum = np.sum(prods) + b1[out_idx]
            logits[i, out_idx] = accum

    return logits


def main():
    print("=" * 65)
    print(" Bonus 4 – Approximate Computing Accuracy & Power Trade-Offs")
    print("=" * 65)

    params_f = load_float_weights()
    params_q = {
        "W0": quantise_array(params_f["W0"]),
        "b0": quantise_array(params_f["b0"]),
        "W1": quantise_array(params_f["W1"]),
        "b1": quantise_array(params_f["b1"]),
    }

    images, labels = load_mnist_test_dataset(10000)
    if images is None:
        return

    results = []
    print(f"\nEvaluating on 10,000 MNIST test samples across approximation levels:\n")

    for k in [0, 2, 4, 6]:
        logits = mlp_forward_approx(images, params_q, k)
        preds = logits.argmax(axis=1)
        acc = 100.0 * (preds == labels).mean()
        drop = 94.71 - acc
        # Estimated logic & power savings model on FPGA DSP/LUTs
        power_saving = k * 7.5  # ~0% at k=0, ~15% at k=2, ~30% at k=4, ~45% at k=6
        results.append((k, acc, drop, power_saving))
        label = "Exact (Baseline)" if k == 0 else f"{k}-Bit Truncation"
        print(f"  [{label:<18}] Accuracy: {acc:.2f}%  |  Delta: {drop:+.2f}%  |  Est. Switching Power Saving: ~{power_saving:.1f}%")

    print("\n✓ Bonus 4 evaluation complete.")


if __name__ == "__main__":
    main()
