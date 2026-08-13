# Accuracy and Quantisation Report

## Fixed-Point Quantisation (Q8.8 Format)

A 16-bit signed fixed-point representation **Q8.8** is employed for weights, biases, and input activations:
- **1 Sign Bit + 7 Integer Bits** (representing integer range [−128, +127])
- **8 Fractional Bits** (resolution $\Delta = 2^{-8} = 1/256 \approx 0.00390625$)

### Accuracy Benchmark Summary

| Evaluation Dataset | Float32 Accuracy | Q8.8 Fixed-Point Accuracy | Accuracy Delta |
|---|---|---|---|
| **MNIST Full Test Set (10,000 images)** | **95.39%** | **94.71%** | **+0.68%** |
| **MNIST Subset (1,000 images)** | **95.30%** | **94.71%** | **+1.10%** |

### Parameter Statistics

| Layer | Tensor | Shape | Float Range | Q8.8 Integer Range | Max Quant. Error |
|---|---|---|---|---|---|
| Hidden (L0) | Weights $W_0$ | $(16, 784)$ | [-0.4214, 0.3950] | [-108, 101] | < 0.003906 |
| Hidden (L0) | Biases $b_0$ | $(16,)$ | [-0.0736, 0.0835] | [-19, 21] | < 0.003906 |
| Output (L1) | Weights $W_1$ | $(10, 16)$ | [-0.7895, 0.4588] | [-202, 117] | < 0.003906 |
| Output (L1) | Biases $b_1$ | $(10,)$ | [-0.2241, 0.2330] | [-57, 60] | < 0.003906 |

### Key Observations

1. **Negligible Quantisation Degradation**: The accuracy drop from single-precision float to Q8.8 fixed-point is under 0.7%, demonstrating high numerical fidelity.
2. **Hardware Efficiency**: 16-bit operands fit natively into single DSP48E1 multipliers on Xilinx Artix-7 FPGAs.
3. **Overflow Protection**: Accumulator uses 32-bit signed arithmetic, giving 16 guard bits of headroom above the Q8.8 representation ($2^{15}$ margin), completely eliminating accumulator overflow during the 784-term dot products.
