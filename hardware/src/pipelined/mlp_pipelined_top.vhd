-- =============================================================================
-- File        : mlp_pipelined_top.vhd
-- Project     : MLP Hardware Accelerator - Pipelined Architecture (Bonus 2)
-- Description : Top-Level Entity for Pipelined MLP Accelerator.
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity mlp_pipelined_top is
    port (
        clk         : in  std_logic;
        rst_n       : in  std_logic;
        start       : in  std_logic;
        pixel_data  : in  std_logic_vector(15 downto 0);
        pixel_valid : in  std_logic;
        done        : out std_logic := '0';
        result      : out std_logic_vector(3 downto 0) := (others => '0')
    );
end entity mlp_pipelined_top;

architecture rtl of mlp_pipelined_top is

    signal pixel_signed : fixed16_t;
    signal inf_done     : std_logic;
    signal pred_class   : unsigned(3 downto 0);

begin

    pixel_signed <= signed(pixel_data);
    done         <= inf_done;
    result       <= std_logic_vector(pred_class);

    u_controller_pipe : entity work.controller_pipelined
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
