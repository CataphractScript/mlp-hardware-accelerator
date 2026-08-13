-- =============================================================================
-- File        : tb_relu.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Testbench for the combinational ReLU unit.
--
--   Tests three cases covering all branches of the ReLU:
--
--   Test 1: Negative input → clamped to zero
--     data_in  = -1.5 in Q8.8 = -384 (0xFE80 as 32-bit: 0xFFFFFE80)
--     Expected : 0 (ReLU clamp)
--
--   Test 2: Positive in-range input → passed through
--     data_in  = 0.75 in Q8.8 = 192 (0x000000C0)
--     Expected : 192 (0x00C0) in 16-bit output
--
--   Test 3: Large positive overflow → saturated to INT16_MAX
--     data_in  = 200.0 in Q8.8 = 51200 (0x0000C800)
--                               > 32767, so saturation applies
--     Expected : 32767 (0x7FFF)
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

use STD.textio.all;
use IEEE.std_logic_textio.all;

entity tb_relu is
end entity tb_relu;

architecture sim of tb_relu is

    -- -------------------------------------------------------------------------
    -- DUT Component
    -- -------------------------------------------------------------------------
    component relu is
        port (
            data_in  : in  fixed32_t;
            data_out : out fixed16_t
        );
    end component relu;

    -- -------------------------------------------------------------------------
    -- DUT Signals
    -- -------------------------------------------------------------------------
    signal data_in  : fixed32_t := (others => '0');
    signal data_out : fixed16_t;

    -- -------------------------------------------------------------------------
    -- Helper Procedure: check and report result
    -- -------------------------------------------------------------------------
    procedure check_result (
        test_name   : in string;
        actual      : in integer;
        expected    : in integer;
        tolerance   : in integer
    ) is
        variable L    : line;
        variable pass : boolean;
    begin
        pass := (actual >= expected - tolerance) and
                (actual <= expected + tolerance);

        write(L, string'("  ["));
        write(L, test_name);
        write(L, string'("] Expected="));
        write(L, expected);
        write(L, string'(" Got="));
        write(L, actual);
        write(L, string'("  -> "));
        if pass then
            write(L, string'("PASS"));
        else
            write(L, string'("FAIL"));
        end if;
        writeline(output, L);
    end procedure check_result;

begin

    -- =========================================================================
    -- DUT Instantiation
    -- =========================================================================
    dut : relu
        port map (
            data_in  => data_in,
            data_out => data_out
        );

    -- =========================================================================
    -- Stimulus Process (combinational: just drive signals and wait small delay)
    -- =========================================================================
    stim_proc : process
        variable L : line;
    begin
        write(L, string'("=== ReLU Testbench Results ==="));
        writeline(output, L);

        -- ------------------------------------------------------------------
        -- Test 1: Negative input -> ReLU clamps to 0
        --   -1.5 * 256 = -384 raw
        --   In Q8.8 32-bit: to_signed(-384, 32) = 0xFFFFFE80
        -- ------------------------------------------------------------------
        data_in <= to_signed(-384, 32);
        wait for 10 ns;
        check_result("Test1: -1.5 -> 0", to_integer(data_out), 0, 0);

        -- ------------------------------------------------------------------
        -- Test 2: In-range positive -> pass through
        --   0.75 * 256 = 192 raw
        -- ------------------------------------------------------------------
        data_in <= to_signed(192, 32);
        wait for 10 ns;
        check_result("Test2: 0.75 -> 0.75", to_integer(data_out), 192, 0);

        -- ------------------------------------------------------------------
        -- Test 3: Large positive -> saturate to INT16_MAX = 32767
        --   200.0 * 256 = 51200 raw (exceeds 32767 -> saturate)
        -- ------------------------------------------------------------------
        data_in <= to_signed(51200, 32);
        wait for 10 ns;
        check_result("Test3: 200.0 -> sat(32767)", to_integer(data_out), 32767, 0);

        -- ------------------------------------------------------------------
        -- Test 4: Exact zero boundary -> passes through as 0
        -- ------------------------------------------------------------------
        data_in <= (others => '0');
        wait for 10 ns;
        check_result("Test4: 0.0 -> 0", to_integer(data_out), 0, 0);

        -- ------------------------------------------------------------------
        -- Test 5: Exactly INT16_MAX -> passes through unchanged
        --   32767 raw = 0x7FFF in 16-bit, fits in 32-bit as 0x00007FFF
        -- ------------------------------------------------------------------
        data_in <= to_signed(32767, 32);
        wait for 10 ns;
        check_result("Test5: 127.996 -> 127.996", to_integer(data_out), 32767, 0);

        -- ------------------------------------------------------------------
        -- Test 6: Just below saturation -> passes through
        --   32766 raw (= 127.9921875)
        -- ------------------------------------------------------------------
        data_in <= to_signed(32766, 32);
        wait for 10 ns;
        check_result("Test6: 32766 -> 32766", to_integer(data_out), 32766, 0);

        write(L, string'("=== ReLU Testbench Complete ==="));
        writeline(output, L);
        wait;
    end process stim_proc;

end architecture sim;
