-- =============================================================================
-- File        : mac_opt8.vhd
-- Project     : MLP Hardware Accelerator - 8-Bit Optimal Quantisation (Bonus 3)
-- Description : Mixed-Precision MAC (16-bit activation x 8-bit weight + 16-bit bias).
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_opt_pkg.all;

entity mac_opt8 is
    port (
        clk        : in  std_logic;
        rst_n      : in  std_logic;
        en         : in  std_logic;
        data_in    : in  fixed16_t;                     -- 16-bit Q8.8 activation
        weight_in  : in  fixed8_t;                      -- 8-bit Q4.4 weight
        bias_in    : in  fixed16_t;                     -- 16-bit Q8.8 bias
        valid_in   : in  std_logic;
        start      : in  std_logic;
        done       : out std_logic := '0';
        result_out : out fixed32_t := (others => '0');  -- 32-bit Q8.8 result
        valid_out  : out std_logic := '0'
    );
end entity mac_opt8;

architecture rtl of mac_opt8 is

    signal accumulator  : fixed32_t := (others => '0');
    signal bias_latched : fixed32_t := (others => '0');
    signal done_i       : std_logic := '0';
    signal valid_out_i  : std_logic := '0';
    signal active       : std_logic := '0';
    signal en_prev      : std_logic := '0';

begin

    mac_proc : process(clk, rst_n)
        variable product : fixed32_t;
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
                    product     := fp_mult_mixed(data_in, weight_in);
                    accumulator <= product;
                else
                    accumulator <= (others => '0');
                end if;

            elsif en = '1' and valid_in = '1' and active = '1' then
                product      := fp_mult_mixed(data_in, weight_in);
                accumulator  <= fp_add(accumulator, product);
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
