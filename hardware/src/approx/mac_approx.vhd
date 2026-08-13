-- =============================================================================
-- File        : mac_approx.vhd
-- Project     : MLP Hardware Accelerator - Approximate Computing (Bonus 4)
-- Description : Multiply-Accumulate unit with integrated Approximate Multiplier.
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity mac_approx is
    generic (
        APPROX_BITS : integer := 4  -- 4-bit lower truncation
    );
    port (
        clk        : in  std_logic;
        rst_n      : in  std_logic;
        en         : in  std_logic;
        data_in    : in  fixed16_t;
        weight_in  : in  fixed16_t;
        bias_in    : in  fixed16_t;
        valid_in   : in  std_logic;
        start      : in  std_logic;
        done       : out std_logic := '0';
        result_out : out fixed32_t := (others => '0');
        valid_out  : out std_logic := '0'
    );
end entity mac_approx;

architecture rtl of mac_approx is

    signal approx_prod  : fixed32_t;
    signal accumulator  : fixed32_t := (others => '0');
    signal bias_latched : fixed32_t := (others => '0');
    signal done_i       : std_logic := '0';
    signal valid_out_i  : std_logic := '0';
    signal active       : std_logic := '0';
    signal en_prev      : std_logic := '0';

begin

    u_approx_mult : entity work.approx_mult
        generic map (
            APPROX_BITS => APPROX_BITS
        )
        port map (
            a_in    => data_in,
            b_in    => weight_in,
            res_out => approx_prod
        );

    mac_proc : process(clk, rst_n)
        variable sum_res : fixed32_t;
    begin
        if rst_n = '0' then
            accumulator  <= (others => '0');
            bias_latched <= (others => '0');
            done_i       <= '0';
            valid_out_i  <= '0';
            result_out   <= (others => '0');
            active       <= '0';
            en_prev      <= '0';

        elsif rising_edge(clk) then
            done_i      <= '0';
            valid_out_i <= '0';
            en_prev     <= en;

            if start = '1' then
                bias_latched <= resize(bias_in, 32);
                active       <= '1';
                done_i       <= '0';

                if en = '1' and valid_in = '1' then
                    accumulator <= approx_prod;
                else
                    accumulator <= (others => '0');
                end if;

            elsif en = '1' and valid_in = '1' and active = '1' then
                accumulator  <= fp_add(accumulator, approx_prod);
                bias_latched <= resize(bias_in, 32);

            elsif en = '0' and en_prev = '1' and active = '1' then
                sum_res     := fp_add(accumulator, bias_latched);
                accumulator <= sum_res;
                result_out  <= sum_res;
                done_i      <= '1';
                valid_out_i <= '1';
                active      <= '0';
            end if;
        end if;
    end process mac_proc;

    done      <= done_i;
    valid_out <= valid_out_i;

end architecture rtl;
