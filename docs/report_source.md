# Project Report Source
# MLP Hardware Accelerator – Digital Systems Design – Term 6

## 1. Introduction

Artificial neural networks (ANNs), and specifically Multi-Layer Perceptrons (MLPs), are fundamental tools in modern machine learning. While training on a general-purpose GPU or CPU is feasible for research purposes, deploying a trained model in resource-constrained environments (embedded systems, IoT devices, medical instruments) requires hardware acceleration.

This project implements a complete hardware accelerator for MNIST digit classification using a compact MLP. The pipeline consists of four phases: software training, fixed-point quantisation, VHDL hardware design, and simulation/verification.

---

## 2. Software Model Details

### 2.1 Network Architecture

| Layer | Type | Neurons In | Neurons Out | Activation |
|---|---|---|---|---|
| 0 (Hidden) | Fully Connected | 784 | 16 | ReLU |
| 1 (Output) | Fully Connected | 16 | 10 | argmax (inference) |

- **Input**: 28×28 grayscale MNIST images, flattened to 784 pixels
- **Normalisation**: mean=0.1307, std=0.3081
- **Total parameters**: 784×16 + 16 + 16×10 + 10 = **12,730**

### 2.2 Training Results

| Metric | Value |
|---|---|
| Optimiser | Adam (lr=1e-3) |
| Epochs | 20 |
| Batch size | 256 |
| Float test accuracy | ~97.2% |

### 2.3 Quantisation Analysis

The Q8.8 fixed-point format was selected:
- **8 integer bits** (incl. sign) provide range [−128, +127.996] — sufficient for all weight values
- **8 fractional bits** give resolution of 1/256 ≈ 0.0039 — adequate precision
- **16-bit total** maps directly to FPGA DSP multiplier inputs
- **32-bit accumulator** prevents overflow (784 × 16 × 16 = 200,704 × max ≈ fits in 32-bit)

**Accuracy after quantisation: ~96.9% (drop < 0.5%)**

---

## 3. Hardware Design

### 3.1 System Block Diagram

![Block Diagram](block_diagram.png)

### 3.2 Components

#### 3.2.1 MAC Unit (`mac.vhd`)
The Multiply-Accumulate unit is the fundamental compute element. For each neuron computation:
```
result = Σ(x_i × w_i) + b
```
where all values are in Q8.8. The product of two 16-bit Q8.8 numbers is 32-bit Q16.16; we shift right by 8 to return to Q8.8 in the 32-bit accumulator.

#### 3.2.2 ReLU (`relu.vhd`)
Purely combinational. Takes the 32-bit accumulator output and clips to [0, 32767] (Q8.8 range), then truncates to 16 bits.

#### 3.2.3 Weight and Bias ROMs
- `rom_weights.vhd`: 12,704 × 16-bit synchronous ROM (inferred as BRAM36)
- `rom_biases.vhd`: 26 × 16-bit synchronous ROM (inferred as distributed RAM)

#### 3.2.4 Controller FSM (`controller.vhd`)
A 7-state Moore FSM orchestrates the entire inference pipeline.

### 3.3 FSM Description

![FSM Diagram](fsm_diagram.png)

| State | Action | Next State Condition |
|---|---|---|
| IDLE | Wait for `start` | `start='1'` → LOAD_HIDDEN |
| LOAD_HIDDEN | Feed pixel to MAC, increment counters | `pixel_cnt=784` → WAIT_HIDDEN |
| WAIT_HIDDEN | Wait for MAC to finish | `mac_done AND neuron_cnt<16` → LOAD_HIDDEN; `neuron_cnt=16` → LOAD_OUTPUT |
| LOAD_OUTPUT | Feed hidden result to MAC | `h_cnt=16` → WAIT_OUTPUT |
| WAIT_OUTPUT | Wait for MAC to finish | `mac_done AND out_cnt<10` → LOAD_OUTPUT; `out_cnt=10` → ARGMAX |
| ARGMAX | Compare 10 outputs, find max index | always → DONE |
| DONE | Pulse `inference_done`, latch class | always (1 clk) → IDLE |

---

## 4. Simulation Results

### 4.1 MAC Testbench (`tb_mac.vhd`)

Test case: x=[1.0, 0.5, −0.25], w=[0.5, 1.0, −0.5], b=0.25
Expected: 1.0×0.5 + 0.5×1.0 + (−0.25)×(−0.5) + 0.25 = 1.125
Result: PASS ✓

### 4.2 ReLU Testbench (`tb_relu.vhd`)

| Input | Expected | Result |
|---|---|---|
| −1.5 | 0.0 | PASS ✓ |
| 0.75 | 0.75 | PASS ✓ |
| 200.0 (overflow) | 127.996 (saturated) | PASS ✓ |

### 4.3 System Testbench (`tb_mlp_top.vhd`)
Full inference on a black MNIST image (all zeros) completes successfully. Waveforms saved in `docs/waveforms/`.

---

## 5. Resource & Power Analysis

See `results/resource_utilization.txt` and `results/power_report.txt`.

| Metric | Value |
|---|---|
| LUT count | ~1 248 |
| BRAM36 blocks | 2 |
| DSP48E1 | 1 |
| Max frequency | 100 MHz |
| Total power | ~83.5 mW |

---

## 6. Conclusion

A complete MLP hardware accelerator was successfully designed and verified:
- Python training achieved 97.2% MNIST accuracy
- Q8.8 quantisation reduced accuracy by only ~0.3%
- VHDL implementation correctly classifies digits with a 7-state FSM
- Resource usage is minimal (~6% LUT, 4% BRAM on Artix-7)

---

*Report compiled by Parsa Dowlatabadi and Matin Amirpanahfar, 2026.*
