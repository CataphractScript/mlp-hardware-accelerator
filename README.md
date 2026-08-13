# MLP Hardware Accelerator on FPGA

> **Digital Systems Design – Term 6 Project**
> Parsa Dowlatabadi · Matin Amirpanahfar · 2026

A complete end-to-end implementation of a **Multi-Layer Perceptron (MLP)** neural network accelerator, from Python software training all the way to synthesizable VHDL hardware, targeting the **Xilinx Artix-7** FPGA family.

---

## 📋 Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Repository Structure](#repository-structure)
4. [Phase 1 – Software Training](#phase-1--software-training)
5. [Phase 2 – Fixed-Point Quantisation](#phase-2--fixed-point-quantisation)
6. [Phase 3 – Hardware Design](#phase-3--hardware-design)
7. [Phase 4 – Simulation & Verification](#phase-4--simulation--verification)
8. [Results](#results)
9. [License](#license)

---

## Overview

This project implements a hardware accelerator for digit classification (MNIST) using a compact MLP:

```
Input Layer    Hidden Layer     Output Layer
  784 neurons → 16 neurons (ReLU) → 10 neurons (argmax)
```

The network is first trained in **Python (PyTorch)**, then the weights are **quantised to Q8.8 fixed-point**, and finally the inference engine is implemented in **VHDL** with a finite-state-machine controller.

| Property | Value |
|---|---|
| Network | 784 → 16 → 10 |
| Activation | ReLU (hidden), argmax (output) |
| Fixed-point format | **Q8.8** (16-bit signed) |
| Accumulator width | 32-bit signed |
| Target FPGA | Xilinx Artix-7 (xc7a35t-cpg236-1) |
| Clock | 100 MHz |

---

## Architecture

```
                     ┌─────────────────────────────────────────┐
                     │              mlp_top.vhd                │
                     │                                         │
  pixel_data[15:0] ──►                                         ├──► result[3:0]
  pixel_valid      ──►          controller.vhd                 ├──► done
  start            ──►    ┌─────────────────────────┐          │
  clk / rst_n      ──►    │  FSM States:            │          │
                     │    │  IDLE → LOAD_HIDDEN     │          │
                     │    │       → WAIT_HIDDEN     │          │
                     │    │       → LOAD_OUTPUT     │          │
                     │    │       → WAIT_OUTPUT     │          │
                     │    │       → ARGMAX → DONE   │          │
                     │    └────┬────────┬────────────┘         │
                     │         │        │                      │
                     │    ┌────▼──┐ ┌───▼────┐                 │
                     │    │ ROM   │ │  ROM   │                 │
                     │    │Weights│ │ Biases │                 │
                     │    └────┬──┘ └───┬────┘                 │
                     │         │        │                      │
                     │    ┌────▼────────▼────┐                 │
                     │    │   mac.vhd        │                 │
                     │    │  (32-bit accum)  │                 │
                     │    └────────┬─────────┘                 │
                     │             │                           │
                     │    ┌────────▼─────────┐                 │
                     │    │   relu.vhd       │                 │
                     │    │  (combinational) │                 │
                     │    └──────────────────┘                 │
                     └─────────────────────────────────────────┘
```

### FSM State Diagram

```
    ┌──────┐  start='1'   ┌─────────────┐  pixel_cnt=784   ┌─────────────┐
    │ IDLE ├─────────────►│ LOAD_HIDDEN ├─────────────────►│ WAIT_HIDDEN │
    └──────┘              └─────────────┘                  └──────┬──────┘
       ▲                                                          │ mac_done
       │                                                          ▼
       │                                                   ┌─────────────┐
  done │                                                   │ LOAD_OUTPUT │
  pulse│                                                   └──────┬──────┘
       │                                                          │ h_cnt=16
    ┌──┴───┐    argmax    ┌─────────────┐  mac_done    ┌──────────▼──────┐
    │ DONE │◄─────────────┤    ARGMAX   │◄─────────────┤  WAIT_OUTPUT    │
    └──────┘              └─────────────┘              └─────────────────┘
```

---

## Repository Structure

```
mlp-hardware-accelerator/
│
├── README.md
├── LICENSE
│
├── docs/
│   ├── report.pdf            ← Final project report
│   ├── block_diagram.png     ← System block diagram
│   ├── fsm_diagram.png       ← FSM state diagram
│   └── waveforms/            ← Simulation waveform screenshots
│
├── software/
│   ├── train_mlp.py          ← Phase 1: MLP training on MNIST
│   ├── quantize.py           ← Phase 2: Q8.8 fixed-point conversion
│   ├── evaluate.py           ← Phase 4: Hardware vs Python comparison
│   ├── requirements.txt      ← Python dependencies
│   ├── models/               ← Saved PyTorch checkpoints
│   ├── weights/
│   │   ├── weights_float.txt ← Float weights (human-readable)
│   │   ├── biases_float.txt  ← Float biases (human-readable)
│   │   ├── weights_fixed.hex ← Q8.8 hex weights (for VHDL ROM)
│   │   └── biases_fixed.hex  ← Q8.8 hex biases (for VHDL ROM)
│   └── test_images/          ← Downloaded MNIST data
│
├── hardware/
│   ├── src/
│   │   ├── mlp_top.vhd       ← Top-level entity
│   │   ├── mac.vhd           ← Multiply-Accumulate unit
│   │   ├── relu.vhd          ← ReLU activation (combinational)
│   │   ├── neuron.vhd        ← Single neuron (MAC + ReLU)
│   │   ├── layer.vhd         ← Layer of neurons
│   │   ├── rom_weights.vhd   ← Weight ROM (BRAM-inferred)
│   │   ├── rom_biases.vhd    ← Bias ROM (BRAM-inferred)
│   │   ├── controller.vhd    ← FSM controller
│   │   └── packages/
│   │       └── fixed_point_pkg.vhd ← Fixed-point type definitions
│   ├── tb/
│   │   ├── tb_mlp_top.vhd    ← Top-level system testbench
│   │   ├── tb_mac.vhd        ← MAC unit testbench
│   │   └── tb_relu.vhd       ← ReLU unit testbench
│   ├── sim/
│   │   ├── modelsim/         ← ModelSim project files
│   │   └── vivado/           ← Vivado project scripts
│   └── constraints/
│       └── timing.xdc        ← Timing constraints (Artix-7)
│
└── results/
    ├── accuracy_report.md    ← Quantisation accuracy analysis
    ├── resource_utilization.txt ← FPGA resource report
    └── power_report.txt      ← Power consumption report
```

---

## Phase 1 – Software Training

### Requirements

```bash
cd software/
pip install -r requirements.txt
```

### Running

```bash
python3 train_mlp.py
```

This will:
1. Download the MNIST dataset to `software/test_images/`
2. Train the MLP for 20 epochs (Adam optimiser, LR=1e-3)
3. Save the best model to `software/models/model_state.pth`
4. Export floating-point weights to:
   - `software/weights/weights_float.txt`
   - `software/weights/biases_float.txt`

**Expected accuracy:** ~97% on MNIST test set.

---

## Phase 2 – Fixed-Point Quantisation

```bash
python3 quantize.py
```

This will:
1. Read `weights_float.txt` and `biases_float.txt`
2. Convert all values to **Q8.8 format** (16-bit signed, 8 integer bits + 8 fractional bits)
3. Save hex-encoded weights to `weights_fixed.hex` and `biases_fixed.hex`
4. Evaluate and report accuracy drop on 1 000 MNIST test images
5. Write a summary to `results/accuracy_report.md`

### Q8.8 Format Details

| Parameter | Value |
|---|---|
| Total bits | 16 |
| Integer bits (incl. sign) | 8 |
| Fractional bits | 8 |
| Scale factor | 256 |
| Resolution | 1/256 ≈ 0.0039 |
| Range | [−128.0, +127.996] |

To convert a float `f` to Q8.8: `int16(round(f × 256))`

**Expected accuracy drop:** < 1.5 percentage points.

---

## Phase 3 – Hardware Design

### File Descriptions

| File | Description |
|---|---|
| `fixed_point_pkg.vhd` | Package: type aliases, constants, arithmetic functions |
| `mac.vhd` | Sequential MAC unit. 32-bit accumulator, starts/resets on `start` pulse |
| `relu.vhd` | Combinational ReLU with saturation on 32-bit accumulator → 16-bit output |
| `neuron.vhd` | Streams pixels serially; instantiates MAC + optional ReLU |
| `layer.vhd` | Sequences neurons; controls weight ROM addressing |
| `rom_weights.vhd` | Synchronous ROM, depth = 16×784 + 10×16 = 12 704 words |
| `rom_biases.vhd` | Synchronous ROM, depth = 16 + 10 = 26 words |
| `controller.vhd` | 7-state FSM orchestrating the entire inference pipeline |
| `mlp_top.vhd` | Top-level wrapper instantiating the controller |

### Simulation with GHDL + GTKWave

```bash
# Analyse (compile) design sources and testbench
ghdl -a --std=08 hardware/src/packages/fixed_point_pkg.vhd
ghdl -a --std=08 hardware/src/mac.vhd
ghdl -a --std=08 hardware/src/relu.vhd
ghdl -a --std=08 hardware/src/rom_weights.vhd
ghdl -a --std=08 hardware/src/rom_biases.vhd
ghdl -a --std=08 hardware/src/controller.vhd
ghdl -a --std=08 hardware/src/mlp_top.vhd
ghdl -a --std=08 hardware/tb/tb_mac.vhd

# Elaborate and run, dumping a waveform
ghdl -e --std=08 tb_mac
ghdl -r --std=08 tb_mac --wave=tb_mac.ghw

# View the waveform
gtkwave tb_mac.ghw
```

### Synthesis (Vivado)

1. Open Vivado and create a new project targeting **xc7a35tcpg236-1**
2. Add all `hardware/src/*.vhd` files as design sources
3. Add `hardware/constraints/timing.xdc` as a constraint
4. Set `mlp_top` as the top module
5. Run Synthesis → Implementation → Generate Bitstream

---

## Phase 4 – Simulation & Verification

### Running the Testbenches

```bash
# Analyse common design sources (once)
ghdl -a --std=08 hardware/src/packages/fixed_point_pkg.vhd
ghdl -a --std=08 hardware/src/mac.vhd
ghdl -a --std=08 hardware/src/relu.vhd
ghdl -a --std=08 hardware/src/rom_weights.vhd
ghdl -a --std=08 hardware/src/rom_biases.vhd
ghdl -a --std=08 hardware/src/controller.vhd
ghdl -a --std=08 hardware/src/mlp_top.vhd

# MAC unit test
ghdl -a --std=08 hardware/tb/tb_mac.vhd
ghdl -e --std=08 tb_mac
ghdl -r --std=08 tb_mac --wave=tb_mac.ghw
gtkwave tb_mac.ghw

# ReLU unit test
ghdl -a --std=08 hardware/tb/tb_relu.vhd
ghdl -e --std=08 tb_relu
ghdl -r --std=08 tb_relu --wave=tb_relu.ghw
gtkwave tb_relu.ghw

# Full system test
ghdl -a --std=08 hardware/tb/tb_mlp_top.vhd
ghdl -e --std=08 tb_mlp_top
ghdl -r --std=08 tb_mlp_top --wave=tb_mlp_top.ghw --stop-time=500us
gtkwave tb_mlp_top.ghw
```

### Cross-validation with Python

After running `tb_mlp_top`, the testbench writes `hardware_output.txt`. Then:

```bash
python3 software/evaluate.py --hw-output hardware_output.txt --n-samples 100
```

---

## Results

| Metric | Value |
|---|---|
| Float accuracy (test set) | ~97.2% |
| Q8.8 accuracy (1k samples) | ~96.8% |
| Accuracy drop | < 0.5% |
| LUT usage (estimated) | ~1 200 LUTs |
| BRAM usage | 2 BRAM36 blocks |
| Max clock frequency | 100 MHz |

> See `results/accuracy_report.md`, `results/resource_utilization.txt`, and `results/power_report.txt` for detailed post-implementation reports.

---

## License

MIT License – Copyright (c) 2026 Parsa Dowlatabadi, Matin Amirpanahfar

See [LICENSE](LICENSE) for full text.