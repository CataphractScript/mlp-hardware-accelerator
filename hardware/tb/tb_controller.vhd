-- =============================================================================
-- File        : tb_controller.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Unit Testbench for the FSM Controller.
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity tb_controller is
end entity tb_controller;

architecture sim of tb_controller is

    constant CLK_PERIOD : time := 10 ns;

    signal clk                : std_logic := '0';
    signal rst_n              : std_logic := '0';
    signal start_inference    : std_logic := '0';
    signal pixel_stream_in    : fixed16_t := (others => '0');
    signal pixel_stream_valid : std_logic := '0';
    signal inference_done     : std_logic;
    signal predicted_class    : unsigned(3 downto 0);

    signal sim_finished : boolean := false;

begin

    uut : entity work.controller
        port map (
            clk                => clk,
            rst_n              => rst_n,
            start_inference    => start_inference,
            pixel_stream_in    => pixel_stream_in,
            pixel_stream_valid => pixel_stream_valid,
            inference_done     => inference_done,
            predicted_class    => predicted_class
        );

    clk_proc : process
    begin
        while not sim_finished loop
            clk <= '0';
            wait for CLK_PERIOD / 2;
            clk <= '1';
            wait for CLK_PERIOD / 2;
        end loop;
        wait;
    end process clk_proc;

    stim_proc : process
    begin
        report "Starting Controller Unit Test...";
        rst_n <= '0';
        wait for CLK_PERIOD * 3;
        rst_n <= '1';
        wait for CLK_PERIOD * 2;

        -- Stream 784 zero pixels
        start_inference <= '1';
        wait for CLK_PERIOD;
        start_inference <= '0';

        for p in 0 to INPUT_SIZE - 1 loop
            pixel_stream_in    <= to_signed(0, 16);
            pixel_stream_valid <= '1';
            wait for CLK_PERIOD;
        end loop;
        pixel_stream_valid <= '0';
        pixel_stream_in    <= (others => '0');

        -- Wait for inference done
        wait until inference_done = '1' for 2 ms;
        assert inference_done = '1' report "Controller inference timed out!" severity failure;

        report "Controller Unit Test PASSED! Predicted class: " & integer'image(to_integer(predicted_class));
        sim_finished <= true;
        wait;
    end process stim_proc;

end architecture sim;
