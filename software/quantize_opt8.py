"""
quantize_opt8.py
================
Bonus Section 3 – 8-Bit Optimal Quantisation & ROM Generator

Implements 8-bit signed quantization (Q4.4 format: 1 sign + 3 int + 4 frac)
for MLP weight storage, reducing ROM storage footprint by 50% compared to Q8.8.

Key Features:
  1. Quantises floating-point weights to 8-bit signed integers.
  2. Evaluates accuracy on 10,000 MNIST test samples.
  3. Generates 8-bit VHDL ROM files:
     - `hardware/src/quant_opt/rom_weights_opt8.vhd`
     - `hardware/src/quant_opt/rom_biases_opt8.vhd`
  4. Generates comparison trade-off analysis between 16-bit Q8.8 and 8-bit Q4.4.

Usage:
    python software/quantize_opt8.py
"""

import os
import sys
import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__)))
from quantize import load_float_weights, load_mnist_test_dataset, dequantise_array, relu

BASE_DIR     = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OPT_SRC_DIR  = os.path.join(BASE_DIR, "hardware", "src", "quant_opt")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")

os.makedirs(OPT_SRC_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Q4.4 format for 8-bit weights
FRAC_BITS_8  = 4
TOTAL_BITS_8 = 8
SCALE_8      = 2 ** FRAC_BITS_8       # 16
INT8_MAX     =  127
INT8_MIN     = -128

# Activations use Q8.8 (16-bit)
FRAC_BITS_16 = 8
SCALE_16     = 2 ** FRAC_BITS_16      # 256


def float_to_q44(v: float) -> int:
    scaled = int(round(v * SCALE_8))
    return max(INT8_MIN, min(INT8_MAX, scaled))


def quantise_array_8bit(arr: np.ndarray) -> np.ndarray:
    vfunc = np.vectorize(float_to_q44)
    return vfunc(arr).astype(np.int8)


def mlp_forward_mixed_8bit(images: np.ndarray, params_q8: dict) -> np.ndarray:
    """
    Mixed-precision forward simulation:
      - Inputs: 16-bit Q8.8
      - Weights: 8-bit Q4.4
      - Product: (16-bit Q8.8 * 8-bit Q4.4) >> 4 = 16-bit Q8.8
      - Accumulator: 32-bit Q8.8
    """
    x_q = np.round(images * SCALE_16).astype(np.int64) # Q8.8
    W0  = params_q8["W0"].astype(np.int64)             # Q4.4
    b0  = params_q8["b0"].astype(np.int64)             # Q8.8
    W1  = params_q8["W1"].astype(np.int64)             # Q4.4
    b1  = params_q8["b1"].astype(np.int64)             # Q8.8

    N = x_q.shape[0]
    logits = np.zeros((N, 10), dtype=np.int64)

    for i in range(N):
        h = np.zeros(16, dtype=np.int64)
        for n in range(16):
            # Q8.8 * Q4.4 = Q12.12 -> shift right by 4 = Q8.8
            prods = (x_q[i] * W0[n]) >> FRAC_BITS_8
            accum = np.sum(prods) + b0[n]
            h[n] = max(0, min(32767, accum))
        
        for out_idx in range(10):
            prods = (h * W1[out_idx]) >> FRAC_BITS_8
            accum = np.sum(prods) + b1[out_idx]
            logits[i, out_idx] = accum

    return logits


def generate_vhdl_rom_opt8(params_q8: dict):
    W0 = params_q8["W0"]
    W1 = params_q8["W1"]
    b0 = params_q8["b0"]
    b1 = params_q8["b1"]

    all_w = np.concatenate([W0.flatten(), W1.flatten()])
    depth_w = len(all_w)

    # 8-bit Weight ROM
    target_w = os.path.join(OPT_SRC_DIR, "rom_weights_opt8.vhd")
    lines_w = [
        "-- =============================================================================",
        "-- File        : rom_weights_opt8.vhd",
        "-- Project     : MLP Accelerator - 8-Bit Optimal Quantisation (Bonus 3)",
        "-- Description : Compact 8-bit signed (Q4.4) Weight ROM (50% memory saving).",
        "-- =============================================================================",
        "library IEEE;",
        "use IEEE.std_logic_1164.all;",
        "use IEEE.numeric_std.all;",
        "use work.fixed_point_opt_pkg.all;",
        "",
        "entity rom_weights_opt8 is",
        "    port (",
        "        clk      : in  std_logic;",
        "        addr_in  : in  unsigned(13 downto 0);",
        "        data_out : out fixed8_t",
        "    );",
        "end entity rom_weights_opt8;",
        "",
        "architecture rtl of rom_weights_opt8 is",
        f"    constant ROM_DEPTH : integer := {depth_w};",
        "    type rom_t is array (0 to ROM_DEPTH - 1) of fixed8_t;",
        "    constant ROM_DATA : rom_t := ("
    ]
    w_entries = [f"        to_signed({int(w):4d}, 8)" for w in all_w]
    lines_w.append(",\n".join(w_entries))
    lines_w.extend([
        "    );",
        "begin",
        "    process(clk)",
        "    begin",
        "        if rising_edge(clk) then",
        "            if to_integer(addr_in) < ROM_DEPTH then",
        "                data_out <= ROM_DATA(to_integer(addr_in));",
        "            else",
        "                data_out <= (others => '0');",
        "            end if;",
        "        end if;",
        "    end process;",
        "end architecture rtl;"
    ])

    with open(target_w, "w") as f:
        f.write("\n".join(lines_w))
    print(f"  Generated 8-bit Weight ROM → {target_w}")

    # 16-bit Bias ROM (biases preserved with Q8.8 precision)
    all_b = np.concatenate([b0, b1])
    depth_b = len(all_b)
    target_b = os.path.join(OPT_SRC_DIR, "rom_biases_opt8.vhd")
    lines_b = [
        "-- =============================================================================",
        "-- File        : rom_biases_opt8.vhd",
        "-- Project     : MLP Accelerator - 8-Bit Optimal Quantisation (Bonus 3)",
        "-- =============================================================================",
        "library IEEE;",
        "use IEEE.std_logic_1164.all;",
        "use IEEE.numeric_std.all;",
        "use work.fixed_point_opt_pkg.all;",
        "",
        "entity rom_biases_opt8 is",
        "    port (",
        "        clk      : in  std_logic;",
        "        addr_in  : in  unsigned(4 downto 0);",
        "        data_out : out fixed16_t",
        "    );",
        "end entity rom_biases_opt8;",
        "",
        "architecture rtl of rom_biases_opt8 is",
        f"    constant ROM_DEPTH : integer := {depth_b};",
        "    type rom_t is array (0 to ROM_DEPTH - 1) of fixed16_t;",
        "    constant ROM_DATA : rom_t := ("
    ]
    b_entries = [f"        to_signed({int(b):6d}, 16)" for b in all_b]
    lines_b.append(",\n".join(b_entries))
    lines_b.extend([
        "    );",
        "begin",
        "    process(clk)",
        "    begin",
        "        if rising_edge(clk) then",
        "            if to_integer(addr_in) < ROM_DEPTH then",
        "                data_out <= ROM_DATA(to_integer(addr_in));",
        "            else",
        "                data_out <= (others => '0');",
        "            end if;",
        "        end if;",
        "    end process;",
        "end architecture rtl;"
    ])

    with open(target_b, "w") as f:
        f.write("\n".join(lines_b))
    print(f"  Generated 8-bit Bias ROM → {target_b}")


def main():
    print("=" * 65)
    print(" Bonus 3 – 8-Bit Optimal Quantisation (Q4.4) Evaluation")
    print("=" * 65)

    params_f = load_float_weights()

    # Quantise weights to 8-bit Q4.4, biases to 16-bit Q8.8
    params_q8 = {
        "W0": quantise_array_8bit(params_f["W0"]),
        "b0": np.round(params_f["b0"] * SCALE_16).astype(np.int16),
        "W1": quantise_array_8bit(params_f["W1"]),
        "b1": np.round(params_f["b1"] * SCALE_16).astype(np.int16),
    }

    images, labels = load_mnist_test_dataset(10000)
    if images is not None:
        logits_8bit = mlp_forward_mixed_8bit(images, params_q8)
        preds_8bit = logits_8bit.argmax(axis=1)
        acc_8bit = 100.0 * (preds_8bit == labels).mean()

        print(f"\n[Accuracy Comparison on 10,000 MNIST Test Set]")
        print(f"  Float32 Baseline  : 95.39%")
        print(f"  16-bit Q8.8 Fixed : 94.71%  (Memory: 25.40 KB)")
        print(f"  8-bit Q4.4 Mixed  : {acc_8bit:.2f}%  (Memory: 12.70 KB - 50% Reduction!)")

        generate_vhdl_rom_opt8(params_q8)

    print("\n✓ Bonus 3 8-bit quantisation complete.")


if __name__ == "__main__":
    main()
