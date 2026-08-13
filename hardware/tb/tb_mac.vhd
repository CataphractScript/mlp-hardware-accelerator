-- =============================================================================
-- File        : tb_mac.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Testbench for the MAC (Multiply-Accumulate) unit.
--
--   Tests the MAC with known Q8.8 values:
--     Inputs  : [1.0,  0.5, -0.25]
--     Weights : [0.5,  1.0, -0.50]
--     Bias    : 0.25
--
--   Expected computation:
--     (1.0 × 0.5) + (0.5 × 1.0) + ((-0.25) × (-0.5)) + 0.25
--     = 0.5 + 0.5 + 0.125 + 0.25
--     = 1.375
--
--   Q8.8 representation:
--     1.0    → 256  (0x0100)
--     0.5    → 128  (0x0080)
--    -0.25   → -64  (0xFFC0)
--     0.25   → 64   (0x0040)
--    -0.50   → -128 (0xFF80)
--
--   Expected result in Q8.8 raw integer:
--     1.375 × 256 = 352 (0x0160)
--
--   Tolerance: ±1 LSB due to rounding during fixed-point multiplication.
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use IEEE.math_real.all;
use work.fixed_point_pkg.all;

-- TEXTIO for PASS/FAIL reporting
use STD.textio.all;
use IEEE.std_logic_textio.all;

entity tb_mac is
    -- Testbench: no ports
end entity tb_mac;

architecture sim of tb_mac is

    -- -------------------------------------------------------------------------
    -- DUT Component
    -- -------------------------------------------------------------------------
    component mac is
        port (
            clk        : in  std_logic;
            rst_n      : in  std_logic;
            en         : in  std_logic;
            data_in    : in  fixed16_t;
            weight_in  : in  fixed16_t;
            bias_in    : in  fixed16_t;
            valid_in   : in  std_logic;
            start      : in  std_logic;
            done       : out std_logic;
            result_out : out fixed32_t;
            valid_out  : out std_logic
        );
    end component mac;

    -- -------------------------------------------------------------------------
    -- Clock and Reset
    -- -------------------------------------------------------------------------
    constant CLK_PERIOD : time := 10 ns;   -- 100 MHz
    signal clk   : std_logic := '0';
    signal rst_n : std_logic := '0';

    -- -------------------------------------------------------------------------
    -- DUT Signals
    -- -------------------------------------------------------------------------
    signal en         : std_logic := '0';
    signal data_in    : fixed16_t := (others => '0');
    signal weight_in  : fixed16_t := (others => '0');
    signal bias_in    : fixed16_t := (others => '0');
    signal valid_in   : std_logic := '0';
    signal mac_start  : std_logic := '0';
    signal mac_done   : std_logic;
    signal result_out : fixed32_t;
    signal valid_out  : std_logic;

    -- -------------------------------------------------------------------------
    -- Test Vectors (Q8.8 raw integer representation)
    --   Value in Q8.8 = real_value × 256, rounded to nearest integer
    -- -------------------------------------------------------------------------
    type test_vec_t is array (0 to 2) of integer;

    -- Inputs: [1.0, 0.5, -0.25] × 256 = [256, 128, -64]
    constant INPUTS  : test_vec_t := (256, 128, -64);

    -- Weights: [0.5, 1.0, -0.5] × 256 = [128, 256, -128]
    constant WEIGHTS : test_vec_t := (128, 256, -128);

    -- Bias: 0.25 × 256 = 64
    constant BIAS_VAL : integer := 64;

    -- Expected result: 1.375 × 256 = 352
    -- Allow ±2 LSB tolerance for fixed-point rounding
    constant EXPECTED   : integer := 352;
    constant TOLERANCE  : integer := 2;

    -- Simulation done flag
    signal sim_done : boolean := false;

begin

    -- =========================================================================
    -- Clock Generation
    -- =========================================================================
    clk <= not clk after CLK_PERIOD / 2 when not sim_done else '0';

    -- =========================================================================
    -- DUT Instantiation
    -- =========================================================================
    dut : mac
        port map (
            clk        => clk,
            rst_n      => rst_n,
            en         => en,
            data_in    => data_in,
            weight_in  => weight_in,
            bias_in    => bias_in,
            valid_in   => valid_in,
            start      => mac_start,
            done       => mac_done,
            result_out => result_out,
            valid_out  => valid_out
        );

    -- =========================================================================
    -- Stimulus Process
    -- =========================================================================
    stim_proc : process
        variable L      : line;
        variable result_int : integer;
        variable pass   : boolean;
    begin
        -- ------------------------------------------------------------------
        -- Phase 1: Apply reset
        -- ------------------------------------------------------------------
        rst_n <= '0';
        en    <= '0';
        wait for 3 * CLK_PERIOD;

        rst_n <= '1';
        wait for CLK_PERIOD;

        -- ------------------------------------------------------------------
        -- Phase 2: Issue START pulse with bias
        --   The bias is registered on the rising edge when start='1'.
        -- ------------------------------------------------------------------
        bias_in   <= to_signed(BIAS_VAL, 16);
        mac_start <= '1';
        en        <= '1';
        wait for CLK_PERIOD;
        mac_start <= '0';

        -- ------------------------------------------------------------------
        -- Phase 3: Stream 3 (data, weight) pairs
        --   Each presented for one clock cycle with valid_in='1'.
        -- ------------------------------------------------------------------
        for i in 0 to 2 loop
            data_in   <= to_signed(INPUTS(i),  16);
            weight_in <= to_signed(WEIGHTS(i), 16);
            valid_in  <= '1';
            wait for CLK_PERIOD;
        end loop;

        -- ------------------------------------------------------------------
        -- Phase 4: De-assert valid and en to signal end of stream
        --   The MAC detects falling edge of 'en' and adds the bias.
        -- ------------------------------------------------------------------
        valid_in <= '0';
        en       <= '0';

        -- ------------------------------------------------------------------
        -- Phase 5: Wait for done signal
        -- ------------------------------------------------------------------
        wait until mac_done = '1';
        wait for CLK_PERIOD;   -- Allow result_out to settle

        -- ------------------------------------------------------------------
        -- Phase 6: Check result
        -- ------------------------------------------------------------------
        result_int := to_integer(result_out);

        write(L, string'("=== MAC Testbench Results ==="));
        writeline(output, L);

        write(L, string'("  Inputs  : [1.0, 0.5, -0.25] Q8.8 = [256, 128, -64]"));
        writeline(output, L);

        write(L, string'("  Weights : [0.5, 1.0, -0.5]  Q8.8 = [128, 256, -128]"));
        writeline(output, L);

        write(L, string'("  Bias    : 0.25  Q8.8 = 64"));
        writeline(output, L);

        write(L, string'("  Expected result (Q8.8 raw): "));
        write(L, EXPECTED);
        write(L, string'(" (= 1.375)"));
        writeline(output, L);

        write(L, string'("  Actual   result (Q8.8 raw): "));
        write(L, result_int);
        write(L, string'(" (= "));
        write(L, real(result_int) / 256.0);
        write(L, string'(")"));
        writeline(output, L);

        -- Check within tolerance
        pass := (result_int >= EXPECTED - TOLERANCE) and
                (result_int <= EXPECTED + TOLERANCE);

        if pass then
            write(L, string'("  >>> PASS <<<"));
        else
            write(L, string'("  >>> FAIL <<< (out of tolerance ±"));
            write(L, TOLERANCE);
            write(L, string'(")"));
        end if;
        writeline(output, L);

        -- ------------------------------------------------------------------
        -- End simulation
        -- ------------------------------------------------------------------
        wait for 5 * CLK_PERIOD;
        sim_done <= true;
        wait;
    end process stim_proc;

end architecture sim;
