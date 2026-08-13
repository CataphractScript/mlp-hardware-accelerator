-- =============================================================================
-- File        : tb_mac_pipelined.vhd
-- Project     : MLP Hardware Accelerator - Pipelined Architecture (Bonus 2)
-- Description : Unit Testbench for 3-Stage Pipelined MAC.
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity tb_mac_pipelined is
end entity tb_mac_pipelined;

architecture sim of tb_mac_pipelined is

    constant CLK_PERIOD : time := 10 ns;

    signal clk        : std_logic := '0';
    signal rst_n      : std_logic := '0';
    signal en         : std_logic := '0';
    signal start      : std_logic := '0';
    signal valid_in   : std_logic := '0';
    signal data_in    : fixed16_t := (others => '0');
    signal weight_in  : fixed16_t := (others => '0');
    signal bias_in    : fixed16_t := (others => '0');
    signal done       : std_logic;
    signal result_out : fixed32_t;
    signal valid_out  : std_logic;

    signal sim_finished : boolean := false;

begin

    uut : entity work.mac_pipelined
        port map (
            clk        => clk,
            rst_n      => rst_n,
            en         => en,
            start      => start,
            valid_in   => valid_in,
            data_in    => data_in,
            weight_in  => weight_in,
            bias_in    => bias_in,
            done       => done,
            result_out => result_out,
            valid_out  => valid_out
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
        -- Test dot product of 4 elements:
        -- pair 0:  1.0 * 2.0 = 2.0 (256 * 512 >> 8 = 512)
        -- pair 1:  0.5 * 4.0 = 2.0 (128 * 1024 >> 8 = 512)
        -- pair 2: -1.0 * 3.0 = -3.0 (-256 * 768 >> 8 = -768)
        -- pair 3:  2.0 * 1.5 = 3.0 (512 * 384 >> 8 = 768)
        -- sum = 2.0 + 2.0 - 3.0 + 3.0 = 4.0 (1024)
        -- bias = 0.25 (64)
        -- expected final = 4.25 (1088)
    begin
        report "Starting Pipelined MAC Unit Test...";
        rst_n <= '0';
        wait for CLK_PERIOD * 3;
        rst_n <= '1';
        wait for CLK_PERIOD;

        -- Element 0 (with start=1)
        start     <= '1';
        en        <= '1';
        valid_in  <= '1';
        data_in   <= to_signed(256, 16);   -- 1.0
        weight_in <= to_signed(512, 16);   -- 2.0
        bias_in   <= to_signed(64, 16);    -- 0.25
        wait for CLK_PERIOD;

        -- Element 1
        start     <= '0';
        data_in   <= to_signed(128, 16);   -- 0.5
        weight_in <= to_signed(1024, 16);  -- 4.0
        wait for CLK_PERIOD;

        -- Element 2
        data_in   <= to_signed(-256, 16);  -- -1.0
        weight_in <= to_signed(768, 16);   -- 3.0
        wait for CLK_PERIOD;

        -- Element 3
        data_in   <= to_signed(512, 16);   -- 2.0
        weight_in <= to_signed(384, 16);   -- 1.5
        wait for CLK_PERIOD;

        -- De-assert enable
        en       <= '0';
        valid_in <= '0';

        -- Await done
        wait until done = '1' for 100 ns;
        assert done = '1' report "MAC did not complete!" severity failure;
        assert to_integer(result_out) = 1088
            report "MAC output mismatch! Expected 1088, got " & integer'image(to_integer(result_out))
            severity failure;

        report "Pipelined MAC Unit Test PASSED! Final Result: " & integer'image(to_integer(result_out)) & " (Expected 1088 = 4.25 in Q8.8)";
        sim_finished <= true;
        wait;
    end process stim_proc;

end architecture sim;
