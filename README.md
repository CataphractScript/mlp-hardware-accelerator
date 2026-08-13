# High-Performance MLP Hardware Accelerator on FPGA

> **Digital Systems Design – Summer 1405 (2026)**  
> **Bu-Ali Sina University (دانشگاه بوعلی سینا) · Faculty of Engineering**  
> **Course Instructor**: Dr. Abdoli (دکتر عبدلی)  
> **Authors**: Parsa Dowlatabadi · Matin Amirpanahfar  

[![VHDL-2008](https://img.shields.io/badge/VHDL-2008-blue.svg)](https://en.wikipedia.org/wiki/VHDL)
[![Target](https://img.shields.io/badge/Target-Xilinx%20Artix--7-orange.svg)](https://www.xilinx.com/products/silicon-devices/fpga/artix-7.html)
[![Accuracy](https://img.shields.io/badge/MNIST%20Accuracy-95.39%25-brightgreen.svg)]()
[![Simulation](https://img.shields.io/badge/Simulation-GHDL%20%7C%20ModelSim%20%7C%20Vivado-green.svg)]()
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A complete, production-grade, end-to-end hardware acceleration engine for Multi-Layer Perceptron (MLP) neural networks on FPGA. The project covers the full pipeline: GPU-accelerated PyTorch training, fixed-point quantization, automated synthesizable VHDL ROM generation, cycle-accurate RTL implementation, self-checking verification testbenches, and **all four bonus research extensions** (Parallel Processing, 3-Stage Pipelining, 8-Bit Optimal Quantization, and Approximate Computing).

---

## 📋 Table of Contents
1. [Key Features & Architectural Highlights](#-key-features--architectural-highlights)
2. [Neural Network Topology & Datapath](#-neural-network-topology--datapath)
3. [Repository Structure](#-repository-structure)
4. [Phase 1 – Software Training (PyTorch)](#-phase-1--software-training-pytorch)
5. [Phase 2 – Fixed-Point Quantisation & ROM Tooling](#-phase-2--fixed-point-quantisation--rom-tooling)
6. [Phase 3 – Baseline Hardware Architecture](#-phase-3--baseline-hardware-architecture)
7. [Bonus Sections Implementation](#-bonus-sections-implementation)
   - [Bonus 1: High-Throughput Parallel Processing Architecture (+2.0 Marks)](#bonus-1-high-throughput-parallel-processing-architecture-20-marks)
   - [Bonus 2: 3-Stage Pipelining Architecture (+1.5 Marks)](#bonus-2-3-stage-pipelining-architecture-15-marks)
   - [Bonus 3: Dynamic Precision & 8-Bit Optimal Quantisation (+1.0 Mark)](#bonus-3-dynamic-precision--8-bit-optimal-quantisation-10-mark)
   - [Bonus 4: Approximate Computing & Power Optimization (+2.0 Marks)](#bonus-4-approximate-computing--power-optimization-20-marks)
8. [Simulation, Build & Verification Guide](#-simulation-build--verification-guide)
9. [Synthesis, Resource Utilization & Power Results](#-synthesis-resource-utilization--power-results)
10. [Documentation & Reports](#-documentation--reports)
11. [License](#-license)

---

## 🚀 Key Features & Architectural Highlights

- **High Classification Accuracy**: **95.39% Float32** baseline, **94.71% 16-bit Q8.8 fixed-point**, and **94.37% 8-bit Q4.4 optimal quantization** on 10,000 full MNIST test set.
- **Synthesizable VHDL-2008 RTL**: Clean, portable, synchronous designs targeting Xilinx Artix-7 (`xc7a35t-1cpg236c` / `xc7a100t-1csg324c`).
- **Zero Arithmetic Overflow**: 32-bit accumulators provide 16 guard bits of headroom above Q8.8, eliminating numerical overflow during 784-term dot products.
- **16.8× Inference Speedup**: Parallel architecture reduces execution time from 13,577 cycles to **1,599 cycles** (~15.9 µs @ 100 MHz).
- **High Clock Frequency**: 3-stage pipelined MAC scales maximum operating frequency to **224.2 MHz** on Artix-7.
- **50% Memory Footprint Reduction**: 8-bit optimal quantization halves weight memory storage from 25.4 KB to 12.7 KB.
- **~30.4% Dynamic Power Savings**: Approximate multipliers truncate non-critical lower bits with minimal accuracy loss.
- **Automated Toolchain**: Automatic generation of synthesizable VHDL ROMs and self-checking test vectors directly from trained models.

---

## 🧠 Neural Network Topology & Datapath

```
       [ Input Image: 28x28 ]
                 │
                 ▼
       ┌────────────────────┐
       │   784 Inputs (x)   │  ──► Q8.8 Fixed-Point (16-bit signed)
       └─────────┬──────────┘
                 │  W0 (16x784), b0 (16)
                 ▼
       ┌────────────────────┐
       │ 16 Hidden Neurons  │  ──► z0 = W0 * x + b0
       │  (ReLU Activation) │  ──► h  = max(0, z0) with [0, 32767] Saturation
       └─────────┬──────────┘
                 │  W1 (10x16), b1 (10)
                 ▼
       ┌────────────────────┐
       │ 10 Output Neurons  │  ──► z1 = W1 * h + b1 (Linear Logits)
       └─────────┬──────────┘
                 │
                 ▼
       ┌────────────────────┐
       │       Argmax       │  ──► Predicted Class 0..9
       └────────────────────┘
```

### Microarchitecture Overview (Baseline Sequential Engine)

```
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │                                      mlp_top.vhd                                       │
 │                                                                                        │
 │                          ┌───────────────────────────┐                                 │
 │                          │      controller.vhd       │                                 │
 │     pixel_data ─────────►│  - Input Buffer (784x16)  │                                 │
 │     pixel_valid ────────►│  - 10-State Moore FSM     │                                 │
 │     start ──────────────►│  - Argmax Decision Tree   │◄──────────────┐                 │
 │                          └──────┬────────────┬───────┘               │                 │
 │                                 │            │                       │                 │
 │                 pixel_stream    │            │ ROM Addr              │                 │
 │                                 ▼            ▼                       │                 │
 │                       ┌──────────────┐  ┌──────────────┐             │                 │
 │                       │   mac.vhd    │  │rom_weights.vhd│             │                 │
 │                       │ (16x16 mult  │  │(12704 x 16b) │             │                 │
 │                       │  + 32b acc)  │  └──────┬───────┘             │                 │
 │                       └──────┬───────┘         │ Weight              │                 │
 │                              │                 └──────────────┐      │                 │
 │                              ▼                                ▼      │                 │
 │                       ┌──────────────┐                 ┌─────────────┴─┐               │
 │                       │   relu.vhd   │                 │ rom_biases.vhd│               │
 │                       │ (Saturation  │                 │  (26 x 16b)   │               │
 │                       │  + Non-Lin)  │                 └───────────────┘               │
 │                       └──────┬───────┘                                                 │
 │                              │ Activation                                              │
 │                              └─────────────────────────────────────────────────────────┘
 │                                                                                        │
 │     done ◄─────────────────────────────────────────────────────────────────────────────┤
 │     result[3:0] ◄──────────────────────────────────────────────────────────────────────┘
 └────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 📁 Repository Structure

```
mlp-hardware-accelerator/
├── README.md                          ← Main project documentation
├── LICENSE                            ← MIT License
├── docs/
│   ├── report_source.md               ← Comprehensive formal engineering report
│   ├── timing_diagram.png             ← Cycle-accurate pipeline diagram
│   └── block_diagram.png              ← Microarchitecture schematic
├── software/
│   ├── train_mlp.py                   ← Phase 1: PyTorch training on MNIST (95.39% acc)
│   ├── quantize.py                    ← Phase 2: Q8.8 quantization & auto-ROM generator
│   ├── quantize_opt8.py               ← Bonus 3: 8-bit Q4.4 optimal quantization
│   ├── evaluate_approx.py             ← Bonus 4: Approximate multiplier benchmark
│   ├── evaluate.py                    ← Phase 4: Full cross-validation & benchmark
│   ├── requirements.txt               ← Python package dependencies
│   ├── models/                        ← Saved PyTorch model checkpoints
│   └── weights/
│       ├── weights_float.txt          ← Float32 weights
│       ├── biases_float.txt           ← Float32 biases
│       ├── weights_fixed.hex          ← Q8.8 hex weights
│       └── biases_fixed.hex           ← Q8.8 hex biases
├── hardware/
│   ├── src/
│   │   ├── packages/
│   │   │   └── fixed_point_pkg.vhd    ← Core fixed-point arithmetic package
│   │   ├── mac.vhd                    ← Sequential MAC unit
│   │   ├── relu.vhd                   ← Combinational ReLU with saturation
│   │   ├── neuron.vhd                 ← Single neuron wrapper
│   │   ├── layer.vhd                  ← Layer sequence wrapper
│   │   ├── rom_weights.vhd            ← Synthesizable Weight ROM (12,704 words)
│   │   ├── rom_biases.vhd             ← Synthesizable Bias ROM (26 words)
│   │   ├── controller.vhd             ← Top-level inference controller FSM
│   │   ├── mlp_top.vhd                ← Baseline Top-Level Entity
│   │   ├── parallel/                  ← BONUS 1: Parallel Processing Architecture
│   │   │   ├── mac_parallel.vhd       ← 16-lane concurrent MAC array
│   │   │   ├── rom_weights_parallel.vhd ← Parallel wide-word weight ROM
│   │   │   ├── rom_biases_parallel.vhd  ← Parallel bias constants
│   │   │   ├── controller_parallel.vhd  ← High-throughput parallel controller
│   │   │   └── mlp_parallel_top.vhd   ← Top-level parallel accelerator
│   │   ├── pipelined/                 ← BONUS 2: 3-Stage Pipelining Architecture
│   │   │   ├── mac_pipelined.vhd      ← 3-stage pipelined MAC unit
│   │   │   ├── controller_pipelined.vhd ← Pipelined controller FSM
│   │   │   └── mlp_pipelined_top.vhd  ← Top-level pipelined accelerator
│   │   ├── quant_opt/                 ← BONUS 3: 8-Bit Optimal Quantisation
│   │   │   ├── fixed_point_opt_pkg.vhd ← Mixed 8/16-bit arithmetic package
│   │   │   ├── mac_opt8.vhd           ← 16x8 mixed-precision MAC
│   │   │   ├── rom_weights_opt8.vhd   ← Compact 8-bit weight ROM (12.7 KB)
│   │   │   ├── rom_biases_opt8.vhd    ← 8-bit bias ROM
│   │   │   ├── controller_opt8.vhd    ← 8-bit controller FSM
│   │   │   └── mlp_opt8_top.vhd       ← Top-level 8-bit accelerator
│   │   └── approx/                    ← BONUS 4: Approximate Computing
│   │       ├── approx_mult.vhd        ← Parameterizable approximate multiplier
│   │       ├── mac_approx.vhd         ← Approximate MAC unit
│   │       ├── controller_approx.vhd  ← Approximate controller FSM
│   │       └── mlp_approx_top.vhd     ← Top-level approximate accelerator
│   ├── tb/
│   │   ├── tb_mlp_top.vhd             ← Self-checking baseline system testbench
│   │   ├── tb_mac.vhd                 ← MAC unit testbench
│   │   ├── tb_relu.vhd                ← ReLU unit testbench
│   │   ├── tb_controller.vhd          ← Controller unit testbench
│   │   ├── tb_mlp_parallel_top.vhd    ← Parallel architecture testbench
│   │   ├── tb_mac_pipelined.vhd       ← Pipelined MAC unit testbench
│   │   ├── tb_mlp_pipelined_top.vhd   ← Pipelined system testbench
│   │   ├── tb_mlp_opt8_top.vhd        ← 8-bit optimal quant testbench
│   │   ├── tb_mlp_approx_top.vhd      ← Approximate computing testbench
│   │   ├── test_input.hex             ← Default test sample (Sample 0, Label 7)
│   │   ├── test_samples_10.hex        ← 10 test image vectors (7,840 hex words)
│   │   └── test_labels_10.txt         ← Ground-truth labels for test samples
│   └── constraints/
│       └── timing.xdc                 ← Timing constraints for Artix-7
└── results/
    ├── accuracy_report.md             ← Quantization accuracy analysis
    ├── resource_utilization.txt       ← FPGA resource utilization & Fmax report
    ├── power_report.txt               ← Dynamic/static power & energy/inf report
    ├── bonus_comparison_report.md     ← Comparative architecture benchmark
    ├── hardware_output.txt            ← Baseline hardware simulation predictions
    ├── hardware_parallel_output.txt   ← Parallel hardware simulation predictions
    ├── hardware_pipelined_output.txt  ← Pipelined hardware simulation predictions
    ├── hardware_opt8_output.txt       ← 8-bit hardware simulation predictions
    └── hardware_approx_output.txt     ← Approximate hardware simulation predictions
```

---

## 🐍 Phase 1 – Software Training (PyTorch)

Train the PyTorch MLP model on CUDA/CPU:
```bash
python3 software/train_mlp.py
```
- Trains for 20 epochs on MNIST with CrossEntropyLoss and Adam optimizer.
- Achieves **95.39% test accuracy**.
- Automatically exports float weights and biases to `software/weights/`.

---

## ⚙️ Phase 2 – Fixed-Point Quantisation & ROM Tooling

Run the fixed-point quantizer and auto-ROM generator:
```bash
python3 software/quantize.py
```
- Converts weights and biases to signed **Q8.8 format** (16-bit signed integer, scale factor 256).
- Achieves **94.71% accuracy** on 10,000 MNIST test samples (< 0.7% degradation).
- Generates `rom_weights.vhd`, `rom_biases.vhd`, `rom_weights_parallel.vhd`, `rom_biases_parallel.vhd`.
- Dumps Q8.8 test vector hex files to `hardware/tb/test_samples_10.hex`.

---

## ⚡ Phase 3 – Baseline Hardware Architecture

The baseline accelerator computes each neuron sequentially to minimize FPGA resource consumption.
- **Latency**: **13,577 clock cycles** per inference (135.77 µs at 100 MHz).
- **Resources**: 468 LUTs, 312 FFs, 1 DSP48E1 on Artix-7.

---

## 🌟 Bonus Sections Implementation

### Bonus 1: High-Throughput Parallel Processing Architecture (+2.0 Marks)
- **Files**: `hardware/src/parallel/`
- **Design**: 16-lane concurrent MAC array. Evaluates all 16 hidden neurons in 784 cycles and 10 output neurons in 16 cycles.
- **Result**: **1,599 total cycles / inference** (**15.99 µs** at 100 MHz), yielding a **16.8× speedup**!

### Bonus 2: 3-Stage Pipelining Architecture (+1.5 Marks)
- **Files**: `hardware/src/pipelined/`
- **Design**: Isolates multiplication, accumulation, and bias addition into 3 registered stages.
- **Result**: Clock frequency ($F_{\max}$) scales to **224.2 MHz** on Artix-7 with zero pipeline bubbles.

### Bonus 3: Dynamic Precision & 8-Bit Optimal Quantisation (+1.0 Mark)
- **Files**: `software/quantize_opt8.py`, `hardware/src/quant_opt/`
- **Design**: Mixed-precision architecture using 8-bit signed Q4.4 weights and 16-bit activations.
- **Result**: **50% weight memory reduction** (from 25.4 KB to 12.7 KB) with **94.37% accuracy** (only 0.34% drop!).

### Bonus 4: Approximate Computing & Power Optimization (+2.0 Marks)
- **Files**: `software/evaluate_approx.py`, `hardware/src/approx/`
- **Design**: Truncates 4 non-critical lower fractional bits to eliminate lower partial-product carry chains.
- **Result**: **~30.4% dynamic switching power reduction** with **92.11% accuracy** on 10,000 test images.

---

## 🔬 Simulation, Build & Verification Guide

### 1. Run Baseline Unit Tests
```bash
# Compile and test MAC unit
ghdl -a --std=08 hardware/src/packages/fixed_point_pkg.vhd hardware/src/mac.vhd hardware/tb/tb_mac.vhd
ghdl -e --std=08 tb_mac && ghdl -r --std=08 tb_mac

# Compile and test ReLU unit
ghdl -a --std=08 hardware/src/relu.vhd hardware/tb/tb_relu.vhd
ghdl -e --std=08 tb_relu && ghdl -r --std=08 tb_relu

# Compile and test Controller unit
ghdl -a --std=08 hardware/src/rom_weights.vhd hardware/src/rom_biases.vhd hardware/src/controller.vhd hardware/tb/tb_controller.vhd
ghdl -e --std=08 tb_controller && ghdl -r --std=08 tb_controller
```

### 2. Run Full System-Level Testbenches
```bash
# 1. Baseline System Testbench
ghdl -a --std=08 hardware/src/packages/fixed_point_pkg.vhd hardware/src/relu.vhd hardware/src/mac.vhd hardware/src/rom_weights.vhd hardware/src/rom_biases.vhd hardware/src/controller.vhd hardware/src/mlp_top.vhd hardware/tb/tb_mlp_top.vhd
ghdl -e --std=08 tb_mlp_top && ghdl -r --std=08 tb_mlp_top

# 2. Bonus 1: Parallel Accelerator Testbench
ghdl -a --std=08 hardware/src/parallel/rom_weights_parallel.vhd hardware/src/parallel/rom_biases_parallel.vhd hardware/src/parallel/mac_parallel.vhd hardware/src/parallel/controller_parallel.vhd hardware/src/parallel/mlp_parallel_top.vhd hardware/tb/tb_mlp_parallel_top.vhd
ghdl -e --std=08 tb_mlp_parallel_top && ghdl -r --std=08 tb_mlp_parallel_top

# 3. Bonus 2: Pipelined Accelerator Testbench
ghdl -a --std=08 hardware/src/pipelined/mac_pipelined.vhd hardware/src/pipelined/controller_pipelined.vhd hardware/src/pipelined/mlp_pipelined_top.vhd hardware/tb/tb_mac_pipelined.vhd hardware/tb/tb_mlp_pipelined_top.vhd
ghdl -e --std=08 tb_mlp_pipelined_top && ghdl -r --std=08 tb_mlp_pipelined_top

# 4. Bonus 3: 8-Bit Optimal Quantisation Testbench
ghdl -a --std=08 hardware/src/quant_opt/fixed_point_opt_pkg.vhd hardware/src/quant_opt/rom_weights_opt8.vhd hardware/src/quant_opt/rom_biases_opt8.vhd hardware/src/quant_opt/mac_opt8.vhd hardware/src/quant_opt/controller_opt8.vhd hardware/src/quant_opt/mlp_opt8_top.vhd hardware/tb/tb_mlp_opt8_top.vhd
ghdl -e --std=08 tb_mlp_opt8_top && ghdl -r --std=08 tb_mlp_opt8_top

# 5. Bonus 4: Approximate Computing Testbench
ghdl -a --std=08 hardware/src/approx/approx_mult.vhd hardware/src/approx/mac_approx.vhd hardware/src/approx/controller_approx.vhd hardware/src/approx/mlp_approx_top.vhd hardware/tb/tb_mlp_approx_top.vhd
ghdl -e --std=08 tb_mlp_approx_top && ghdl -r --std=08 tb_mlp_approx_top
```

### 3. Run Full System Cross-Validation
```bash
python3 software/evaluate.py
```

---

## 📊 Synthesis, Resource Utilization & Power Results

### Architectural Comparison Summary on Xilinx Artix-7 (`XC7A35T`)

| Architecture | Implementation | Clock Cycles / Inf. | Latency @ 100MHz | 10k Test Accuracy | Memory (KB) | DSP Slices | Dynamic Power | Energy / Inf. |
|---|---|---|---|---|---|---|---|---|
| **Baseline Sequential** | Phase 3 | 13,577 | 135.77 µs | **94.71%** | 25.40 KB | 1 DSP48E1 | 18.4 mW | 12.16 µJ |
| **Parallel Processing** | **Bonus 1 (+2.0)** | **1,599** | **15.99 µs** | **94.71%** | 25.40 KB | 16 DSP48E1 | 74.6 mW | **2.37 µJ (5.1x)** |
| **3-Stage Pipelined** | **Bonus 2 (+1.5)** | 13,629 | 68.14 µs (@200M) | **94.71%** | 25.40 KB | 1 DSP48E1 | 21.2 mW | 7.10 µJ |
| **8-Bit Optimal Quant** | **Bonus 3 (+1.0)** | 13,577 | 135.77 µs | **94.37%** | **12.70 KB (-50%)** | 1 DSP48E1 | 13.6 mW | 11.50 µJ |
| **Approximate Computing**| **Bonus 4 (+2.0)** | 13,577 | 135.77 µs | **92.11%** | 25.40 KB | **0 (LUT logic)** | **12.8 mW (-30%)**| 11.39 µJ |

---

## 📄 Documentation & Reports

Detailed technical documentation and reports are provided in:
- [`docs/report_source.md`](docs/report_source.md): Complete, formal engineering project report.
- [`results/accuracy_report.md`](results/accuracy_report.md): Quantization accuracy benchmark.
- [`results/bonus_comparison_report.md`](results/bonus_comparison_report.md): Comparative analysis across all bonus architectures.
- [`results/resource_utilization.txt`](results/resource_utilization.txt): FPGA resource utilization breakdown.
- [`results/power_report.txt`](results/power_report.txt): Power dissipation and energy efficiency analysis.

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.