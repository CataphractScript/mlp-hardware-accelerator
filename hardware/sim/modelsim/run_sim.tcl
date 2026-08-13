##############################################################################
## run_sim.tcl  –  ModelSim simulation script for mlp-hardware-accelerator
##
## Usage (from repo root):
##     vsim -do hardware/sim/modelsim/run_sim.tcl
##
## Or inside ModelSim console:
##     do hardware/sim/modelsim/run_sim.tcl
##############################################################################

# ── Create and map a fresh work library ──────────────────────────────────────
if {[file exists work]} {
    vdel -lib work -all
}
vlib work
vmap work work

# ── Compile sources in dependency order ──────────────────────────────────────
puts "=== Compiling VHDL sources ==="

# 1. Package (must be compiled first)
vcom -2008 -work work ../../src/packages/fixed_point_pkg.vhd

# 2. Leaf components
vcom -2008 -work work ../../src/relu.vhd
vcom -2008 -work work ../../src/mac.vhd

# 3. ROM components
vcom -2008 -work work ../../src/rom_weights.vhd
vcom -2008 -work work ../../src/rom_biases.vhd

# 4. Higher-level components
vcom -2008 -work work ../../src/neuron.vhd
vcom -2008 -work work ../../src/layer.vhd
vcom -2008 -work work ../../src/controller.vhd
vcom -2008 -work work ../../src/mlp_top.vhd

# 5. Testbenches
vcom -2008 -work work ../../tb/tb_relu.vhd
vcom -2008 -work work ../../tb/tb_mac.vhd
vcom -2008 -work work ../../tb/tb_mlp_top.vhd

puts "=== Compilation complete ==="

# ── Simulation selection ──────────────────────────────────────────────────────
# Change this variable to run a specific testbench:
#   tb_relu, tb_mac, tb_mlp_top
set TB_NAME "tb_mlp_top"

puts "=== Starting simulation: $TB_NAME ==="
vsim -t 1ns work.$TB_NAME

# Add all signals to wave window
add wave -recursive *

# Run simulation
run -all

puts "=== Simulation complete ==="
