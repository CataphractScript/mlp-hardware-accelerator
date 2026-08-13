-- =============================================================================
-- File        : mac_pipelined.vhd
-- Project     : MLP Hardware Accelerator - Pipelined Architecture (Bonus 2)
-- Description : 3-Stage Pipelined Multiply-Accumulate (MAC) Unit.
--
--   Pipeline Stages:
--     Stage 1 (EX1): Operand Registration & Multiplier (16-bit x 16-bit -> 32-bit Q8.8)
--     Stage 2 (EX2): Accumulator Pipeline Register (32-bit running sum)
--     Stage 3 (WB) : Bias Addition, Saturation & Result Latch
--
--   Sustained Throughput: 1 operation / clock cycle at high Fmax (> 200 MHz).
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity mac_pipelined is
    port (
        clk        : in  std_logic;
        rst_n      : in  std_logic;
        en         : in  std_logic;
        start      : in  std_logic;
        valid_in   : in  std_logic;
        data_in    : in  fixed16_t;
        weight_in  : in  fixed16_t;
        bias_in    : in  fixed16_t;
        done       : out std_logic := '0';
        result_out : out fixed32_t := (others => '0');
        valid_out  : out std_logic := '0'
    );
end entity mac_pipelined;

architecture rtl of mac_pipelined is

    -- Stage 1 registers (Multiplier)
    signal mult_reg      : fixed32_t := (others => '0');
    signal s1_valid      : std_logic := '0';
    signal s1_start      : std_logic := '0';
    signal s1_bias       : fixed32_t := (others => '0');
    signal s1_last       : std_logic := '0';

    -- Stage 2 registers (Accumulator)
    signal accum_reg     : fixed32_t := (others => '0');
    signal s2_bias       : fixed32_t := (others => '0');
    signal s2_last       : std_logic := '0';

    -- Stage 3 registers (Output)
    signal done_i        : std_logic := '0';
    signal valid_out_i   : std_logic := '0';

    signal en_prev       : std_logic := '0';

begin

    -- -------------------------------------------------------------------------
    -- Stage 1: Multiplication Pipeline Stage
    -- -------------------------------------------------------------------------
    stage1_proc : process(clk, rst_n)
        variable prod : fixed32_t;
    begin
        if rst_n = '0' then
            mult_reg <= (others => '0');
            s1_valid <= '0';
            s1_start <= '0';
            s1_bias  <= (others => '0');
            s1_last  <= '0';
            en_prev  <= '0';
        elsif rising_edge(clk) then
            en_prev <= en;

            if en = '1' and valid_in = '1' then
                prod     := fp_mult(data_in, weight_in);
                mult_reg <= prod;
                s1_valid <= '1';
                s1_start <= start;
                s1_bias  <= resize(bias_in, 32);
                s1_last  <= '0';
            elsif en = '0' and en_prev = '1' then
                -- Final bubble indicating stream end
                s1_valid <= '0';
                s1_start <= '0';
                s1_last  <= '1';
            else
                s1_valid <= '0';
                s1_start <= '0';
                s1_last  <= '0';
            end if;
        end if;
    end process stage1_proc;

    -- -------------------------------------------------------------------------
    -- Stage 2: Accumulation Pipeline Stage
    -- -------------------------------------------------------------------------
    stage2_proc : process(clk, rst_n)
    begin
        if rst_n = '0' then
            accum_reg <= (others => '0');
            s2_bias   <= (others => '0');
            s2_last   <= '0';
        elsif rising_edge(clk) then
            s2_last <= s1_last;

            if s1_valid = '1' then
                s2_bias <= s1_bias;
                if s1_start = '1' then
                    accum_reg <= mult_reg;
                else
                    accum_reg <= fp_add(accum_reg, mult_reg);
                end if;
            end if;
        end if;
    end process stage2_proc;

    -- -------------------------------------------------------------------------
    -- Stage 3: Bias Addition & Write-Back
    -- -------------------------------------------------------------------------
    stage3_proc : process(clk, rst_n)
        variable final_sum : fixed32_t;
    begin
        if rst_n = '0' then
            result_out  <= (others => '0');
            done_i      <= '0';
            valid_out_i <= '0';
        elsif rising_edge(clk) then
            done_i      <= '0';
            valid_out_i <= '0';

            if s2_last = '1' then
                final_sum   := fp_add(accum_reg, s2_bias);
                result_out  <= final_sum;
                done_i      <= '1';
                valid_out_i <= '1';
            end if;
        end if;
    end process stage3_proc;

    done      <= done_i;
    valid_out <= valid_out_i;

end architecture rtl;
