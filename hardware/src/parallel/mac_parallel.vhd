-- =============================================================================
-- File        : mac_parallel.vhd
-- Project     : MLP Hardware Accelerator - Parallel Architecture (Bonus 1)
-- Description : 16-lane Parallel Multiply-Accumulate (MAC) Array.
--
--   Computes 16 MAC operations simultaneously in 1 cycle:
--     - Hidden Layer: 1 input pixel broadcast to 16 neurons with 16 weights
--     - Output Layer: 1 hidden activation broadcast to 10 neurons with 10 weights
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity mac_parallel is
    port (
        clk             : in  std_logic;
        rst_n           : in  std_logic;
        en              : in  std_logic;
        start           : in  std_logic;
        valid_in        : in  std_logic;
        data_in         : in  fixed16_t;                      -- Broadcast scalar input activation
        hidden_weights  : in  fixed16_array_hidden_t;         -- 16 weights for hidden layer
        output_weights  : in  fixed16_array_output_t;         -- 10 weights for output layer
        hidden_biases   : in  fixed16_array_hidden_t;         -- 16 biases for hidden layer
        output_biases   : in  fixed16_array_output_t;         -- 10 biases for output layer
        is_output_layer : in  std_logic;                      -- '0' = Hidden (16), '1' = Output (10)
        done            : out std_logic := '0';
        hidden_results  : out fixed16_array_hidden_t := (others => (others => '0')); -- After ReLU
        output_results  : out fixed16_array_output_t := (others => (others => '0'))  -- Saturated logits
    );
end entity mac_parallel;

architecture rtl of mac_parallel is

    signal accumulators : fixed32_array_hidden_t := (others => (others => '0'));
    signal active       : std_logic := '0';
    signal en_prev      : std_logic := '0';
    signal done_i       : std_logic := '0';

begin

    parallel_proc : process(clk, rst_n)
        variable prod : fixed32_t;
        variable sum  : fixed32_t;
        variable wt   : fixed16_t;
        variable bi   : fixed16_t;
    begin
        if rst_n = '0' then
            accumulators   <= (others => (others => '0'));
            active         <= '0';
            en_prev        <= '0';
            done_i         <= '0';
            hidden_results <= (others => (others => '0'));
            output_results <= (others => (others => '0'));

        elsif rising_edge(clk) then
            done_i  <= '0';
            en_prev <= en;

            if start = '1' then
                active <= '1';
                done_i <= '0';

                -- Initialize accumulation
                for i in 0 to HIDDEN_SIZE - 1 loop
                    if is_output_layer = '0' then
                        wt := hidden_weights(i);
                    else
                        if i < OUTPUT_SIZE then
                            wt := output_weights(i);
                        else
                            wt := (others => '0');
                        end if;
                    end if;

                    if en = '1' and valid_in = '1' then
                        prod := fp_mult(data_in, wt);
                        accumulators(i) <= prod;
                    else
                        accumulators(i) <= (others => '0');
                    end if;
                end loop;

            elsif en = '1' and valid_in = '1' and active = '1' then
                -- Accumulate next product in parallel
                for i in 0 to HIDDEN_SIZE - 1 loop
                    if is_output_layer = '0' then
                        wt := hidden_weights(i);
                    else
                        if i < OUTPUT_SIZE then
                            wt := output_weights(i);
                        else
                            wt := (others => '0');
                        end if;
                    end if;

                    prod := fp_mult(data_in, wt);
                    accumulators(i) <= fp_add(accumulators(i), prod);
                end loop;

            elsif en = '0' and en_prev = '1' and active = '1' then
                -- Final bias addition and activation
                if is_output_layer = '0' then
                    -- Hidden Layer: Add bias + ReLU
                    for i in 0 to HIDDEN_SIZE - 1 loop
                        bi  := hidden_biases(i);
                        sum := fp_add(accumulators(i), resize(bi, 32));
                        hidden_results(i) <= fp_relu(sum);
                    end loop;
                else
                    -- Output Layer: Add bias + Saturation
                    for i in 0 to OUTPUT_SIZE - 1 loop
                        bi  := output_biases(i);
                        sum := fp_add(accumulators(i), resize(bi, 32));
                        output_results(i) <= fp_saturate16(sum);
                    end loop;
                end if;

                done_i <= '1';
                active <= '0';
            end if;
        end if;
    end process parallel_proc;

    done <= done_i;

end architecture rtl;
