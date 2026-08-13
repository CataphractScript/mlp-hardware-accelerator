-- =============================================================================
-- File        : mlp_parallel_top.vhd
-- Project     : MLP Hardware Accelerator - Parallel Architecture (Bonus 1)
-- Description : Top-Level Entity for High-Throughput Parallel MLP Accelerator.
--
--   Architecture : 784 Inputs → 16 Hidden Neurons (Parallel) → 10 Output Neurons (Parallel)
--   Arithmetic   : Q8.8 Signed 16-bit Fixed-Point
--   Latency      : ~805 Clock Cycles / Inference (~8 µs at 100 MHz)
--   Throughput   : ~124,000 Inferences / second
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity mlp_parallel_top is
    port (
        clk         : in  std_logic;                                      -- System Clock (100 MHz)
        rst_n       : in  std_logic;                                      -- Active-Low Asynchronous Reset
        start       : in  std_logic;                                      -- Trigger Inference
        pixel_data  : in  std_logic_vector(15 downto 0);                  -- Q8.8 Pixel Input
        pixel_valid : in  std_logic;                                      -- Handshake Valid
        done        : out std_logic := '0';                               -- Inference Complete
        result      : out std_logic_vector(3 downto 0) := (others => '0') -- Predicted Digit 0-9
    );
end entity mlp_parallel_top;

architecture rtl of mlp_parallel_top is

    signal pixel_signed : fixed16_t;
    signal inf_done     : std_logic;
    signal pred_class   : unsigned(3 downto 0);

begin

    pixel_signed <= signed(pixel_data);
    done         <= inf_done;
    result       <= std_logic_vector(pred_class);

    u_controller_par : entity work.controller_parallel
        port map (
            clk                => clk,
            rst_n              => rst_n,
            start_inference    => start,
            pixel_stream_in    => pixel_signed,
            pixel_stream_valid => pixel_valid,
            inference_done     => inf_done,
            predicted_class    => pred_class
        );

end architecture rtl;
