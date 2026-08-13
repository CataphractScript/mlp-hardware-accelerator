# ==============================================================================
# File        : timing.xdc
# Project     : MLP Hardware Accelerator (784→16→10)
# Target      : Xilinx Artix-7  xc7a35tcpg236-1
# Tool        : Vivado 2022.x
# Description : Timing and I/O constraints for the MLP accelerator top-level.
#
#   This file defines:
#     1. Primary clock (100 MHz on CLK pin)
#     2. Input delay constraints relative to the clock
#     3. Output delay constraints relative to the clock
#     4. False path exclusions for asynchronous reset
#
#   Methodology:
#     - All I/O delays are estimated at 2 ns input / 2 ns output to represent
#       typical board-level traces on an Artix-7 development board (e.g. Basys3).
#     - Adjust these values to match your actual PCB trace lengths and
#       source/sink device timing specifications.
#
#   Pin Assignments:
#     The assignments below use Basys3 board conventions (Digilent).
#     Change pin names to match your actual FPGA board.
#
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. Primary Clock Constraint
#    Defines a 100 MHz clock (period = 10 ns) on the CLK input pin.
#    The Artix-7 xc7a35t can achieve this frequency with significant margin.
# ------------------------------------------------------------------------------
create_clock -period 10.000 \
             -name sys_clk \
             -waveform {0.000 5.000} \
             [get_ports clk]

# ------------------------------------------------------------------------------
# 2. Clock Source Uncertainty
#    Accounts for board-level jitter and PLL/MMCM output jitter.
# ------------------------------------------------------------------------------
set_clock_uncertainty -setup 0.200 [get_clocks sys_clk]
set_clock_uncertainty -hold  0.100 [get_clocks sys_clk]

# ------------------------------------------------------------------------------
# 3. Input Delay Constraints
#    Specifies the maximum and minimum delay from source device to FPGA input.
#    Applies to all input ports except the clock.
#
#    Signals constrained:
#      rst_n          : Active-low reset (async, false-pathed below)
#      start          : Start inference pulse
#      pixel_data     : Q8.8 pixel bus (16 bits)
#      pixel_valid    : Pixel valid handshake
# ------------------------------------------------------------------------------
set_input_delay -clock [get_clocks sys_clk] \
                -max 2.000 \
                [get_ports {rst_n start pixel_data[*] pixel_valid}]

set_input_delay -clock [get_clocks sys_clk] \
                -min 0.500 \
                [get_ports {rst_n start pixel_data[*] pixel_valid}]

# ------------------------------------------------------------------------------
# 4. Output Delay Constraints
#    Specifies how early outputs must be stable before the receiving device's
#    clock edge.
#
#    Signals constrained:
#      done   : Inference complete pulse
#      result : 4-bit predicted class
# ------------------------------------------------------------------------------
set_output_delay -clock [get_clocks sys_clk] \
                 -max 2.000 \
                 [get_ports {done result[*]}]

set_output_delay -clock [get_clocks sys_clk] \
                 -min -0.500 \
                 [get_ports {done result[*]}]

# ------------------------------------------------------------------------------
# 5. False Path for Asynchronous Reset
#    The rst_n signal is an asynchronous reset: it does not need to meet
#    setup/hold timing relative to the clock. A false path prevents Vivado
#    from reporting a timing violation on this signal.
# ------------------------------------------------------------------------------
set_false_path -from [get_ports rst_n]

# ------------------------------------------------------------------------------
# 6. Pin Location Assignments (Basys3 / Artix-7 xc7a35t)
#    Modify these LOC constraints to match your target board's pinout.
#    The values below are for the Basys3 board (Digilent).
#
#    Clock: W5 (100 MHz oscillator on Basys3)
#    Reset: T18 (active-low, typically a button on Basys3 — BTNU)
#    Pixel data bus: JA header (8-pin Pmod) — lower 8 bits
#                   JB header (8-pin Pmod) — upper 8 bits
#    pixel_valid: V10 (SW0 on Basys3 or external Pmod pin)
#    done:   U16 (LD0 on Basys3)
#    result: E19 (LD1), U19 (LD2), V19 (LD3), W18 (LD4) on Basys3
# ------------------------------------------------------------------------------

# Clock
set_property PACKAGE_PIN W5  [get_ports clk]
set_property IOSTANDARD  LVCMOS33 [get_ports clk]

# Reset (active-low button, BTNU on Basys3)
set_property PACKAGE_PIN T18 [get_ports rst_n]
set_property IOSTANDARD  LVCMOS33 [get_ports rst_n]

# Start signal (SW15 on Basys3)
set_property PACKAGE_PIN R2  [get_ports start]
set_property IOSTANDARD  LVCMOS33 [get_ports start]

# pixel_valid (SW14 on Basys3)
set_property PACKAGE_PIN T1  [get_ports pixel_valid]
set_property IOSTANDARD  LVCMOS33 [get_ports pixel_valid]

# pixel_data[0..7] — JA Pmod header (JA1..JA4, JA7..JA10 on Basys3)
set_property PACKAGE_PIN J1  [get_ports {pixel_data[0]}]
set_property PACKAGE_PIN L2  [get_ports {pixel_data[1]}]
set_property PACKAGE_PIN J2  [get_ports {pixel_data[2]}]
set_property PACKAGE_PIN G2  [get_ports {pixel_data[3]}]
set_property PACKAGE_PIN H1  [get_ports {pixel_data[4]}]
set_property PACKAGE_PIN K2  [get_ports {pixel_data[5]}]
set_property PACKAGE_PIN H2  [get_ports {pixel_data[6]}]
set_property PACKAGE_PIN G3  [get_ports {pixel_data[7]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[0]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[1]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[2]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[3]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[4]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[5]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[6]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[7]}]

# pixel_data[8..15] — JB Pmod header
set_property PACKAGE_PIN A14 [get_ports {pixel_data[8]}]
set_property PACKAGE_PIN A16 [get_ports {pixel_data[9]}]
set_property PACKAGE_PIN B15 [get_ports {pixel_data[10]}]
set_property PACKAGE_PIN B16 [get_ports {pixel_data[11]}]
set_property PACKAGE_PIN A15 [get_ports {pixel_data[12]}]
set_property PACKAGE_PIN A17 [get_ports {pixel_data[13]}]
set_property PACKAGE_PIN C15 [get_ports {pixel_data[14]}]
set_property PACKAGE_PIN C16 [get_ports {pixel_data[15]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[8]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[9]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[10]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[11]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[12]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[13]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[14]}]
set_property IOSTANDARD LVCMOS33 [get_ports {pixel_data[15]}]

# done output (LED LD0 on Basys3)
set_property PACKAGE_PIN U16 [get_ports done]
set_property IOSTANDARD  LVCMOS33 [get_ports done]

# result[0..3] (LEDs LD1..LD4 on Basys3)
set_property PACKAGE_PIN E19 [get_ports {result[0]}]
set_property PACKAGE_PIN U19 [get_ports {result[1]}]
set_property PACKAGE_PIN V19 [get_ports {result[2]}]
set_property PACKAGE_PIN W18 [get_ports {result[3]}]
set_property IOSTANDARD LVCMOS33 [get_ports {result[0]}]
set_property IOSTANDARD LVCMOS33 [get_ports {result[1]}]
set_property IOSTANDARD LVCMOS33 [get_ports {result[2]}]
set_property IOSTANDARD LVCMOS33 [get_ports {result[3]}]

# ------------------------------------------------------------------------------
# 7. Configuration / Bitstream Settings
# ------------------------------------------------------------------------------
set_property CFGBVS VCCO          [current_design]
set_property CONFIG_VOLTAGE 3.3   [current_design]
