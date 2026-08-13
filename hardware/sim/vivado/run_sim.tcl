##############################################################################
## run_sim.tcl  –  Vivado simulation script for mlp-hardware-accelerator
##
## Usage (batch mode from repo root):
##     vivado -mode batch -source hardware/sim/vivado/run_sim.tcl
##
## Usage (Vivado Tcl Console):
##     source hardware/sim/vivado/run_sim.tcl
##############################################################################

# ── Project settings ─────────────────────────────────────────────────────────
set PART "xc7a35tcpg236-1"
set PROJ_NAME "mlp_accelerator_sim"
set PROJ_DIR  "./vivado_proj"

# ── Source file lists (relative to repo root) ─────────────────────────────────
set SRC_FILES {
    hardware/src/packages/fixed_point_pkg.vhd
    hardware/src/relu.vhd
    hardware/src/mac.vhd
    hardware/src/rom_weights.vhd
    hardware/src/rom_biases.vhd
    hardware/src/neuron.vhd
    hardware/src/layer.vhd
    hardware/src/controller.vhd
    hardware/src/mlp_top.vhd
}

set TB_FILES {
    hardware/tb/tb_relu.vhd
    hardware/tb/tb_mac.vhd
    hardware/tb/tb_mlp_top.vhd
}

# ── Create project ────────────────────────────────────────────────────────────
create_project $PROJ_NAME $PROJ_DIR -part $PART -force

# Set VHDL-2008 as default
set_property file_type {VHDL 2008} [get_files *.vhd]

# ── Add source files ──────────────────────────────────────────────────────────
foreach f $SRC_FILES {
    add_files -norecurse $f
}

foreach f $TB_FILES {
    add_files -norecurse -simulation_only $f
}

# ── Set top-level for simulation ──────────────────────────────────────────────
set_property top tb_mlp_top [get_filesets sim_1]
set_property top_lib work   [get_filesets sim_1]

# ── Set VHDL-2008 standard ───────────────────────────────────────────────────
set_property file_type {VHDL 2008} [get_files -of_objects [get_filesets sources_1]]
set_property file_type {VHDL 2008} [get_files -of_objects [get_filesets sim_1]]

# ── Run simulation ────────────────────────────────────────────────────────────
puts "=== Launching behavioural simulation ==="
launch_simulation

# Run for 500 microseconds
run 500us

# Save waveform
save_wave_config wave.wcfg

puts "=== Simulation complete. Check wave window. ==="
