-- =============================================================================
-- File        : mac.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Multiply-Accumulate (MAC) unit for Q8.8 fixed-point arithmetic.
--
--   Operation : result = Σ(data_in[i] × weight_in[i]) + bias_in
--
--   Fixed-Point Arithmetic (Q8.8):
--     product = (data_in × weight_in) >> 8   [32-bit Q8.8 result]
--     accumulator += product                  [32-bit running sum]
--     result_out = accumulator + bias
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity mac is
    port (
        clk        : in  std_logic;                     -- System clock
        rst_n      : in  std_logic;                     -- Active-low async reset
        en         : in  std_logic;                     -- Enable MAC operation
        data_in    : in  fixed16_t;                     -- Input activation Q8.8
        weight_in  : in  fixed16_t;                     -- Weight Q8.8
        bias_in    : in  fixed16_t;                     -- Bias Q8.8
        valid_in   : in  std_logic;                     -- Data pair is valid
        start      : in  std_logic;                     -- Start / clear accumulator
        done       : out std_logic := '0';              -- Accumulation complete
        result_out : out fixed32_t := (others => '0');  -- Final MAC result Q8.8 (32-bit)
        valid_out  : out std_logic := '0'               -- result_out is valid
    );
end entity mac;

architecture rtl of mac is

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
                    product     := fp_mult(data_in, weight_in);
                    accumulator <= product;
                else
                    accumulator <= (others => '0');
                end if;

            elsif en = '1' and valid_in = '1' and active = '1' then
                product      := fp_mult(data_in, weight_in);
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
