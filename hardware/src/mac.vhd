-- =============================================================================
-- File        : mac.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Multiply-Accumulate (MAC) unit for Q8.8 fixed-point arithmetic.
--
--   Operation : result = Σ(data_in[i] × weight_in[i]) + bias_in
--
--   The MAC receives one (data, weight) pair per clock cycle when 'en' is
--   high and 'valid_in' is asserted. A 'start' pulse clears the accumulator
--   and registers the bias at the beginning of a new dot-product operation.
--   After the caller de-asserts 'en' (or asserts 'start' again), 'done' is
--   raised and 'valid_out' accompanies the final result on 'result_out'.
--
--   Fixed-Point Arithmetic (Q8.8):
--     product = (data_in × weight_in) >> 8   [32-bit Q8.8 result]
--     accumulator += product                  [running sum]
--   Final addition of bias occurs when 'done' is requested by the controller.
--
-- Ports:
--   clk        : System clock (rising-edge triggered)
--   rst_n      : Asynchronous active-low reset
--   en         : Enable signal; MAC only processes when en='1'
--   data_in    : Current input activation (Q8.8, 16-bit signed)
--   weight_in  : Current weight value    (Q8.8, 16-bit signed)
--   bias_in    : Bias for this neuron    (Q8.8, 16-bit signed)
--   valid_in   : Indicates data_in/weight_in are valid this clock
--   start      : Pulse: clears accumulator, latches bias, starts new MAC op
--   done       : Asserted one cycle after the last valid_in, bias has been added
--   result_out : Final accumulated result (32-bit signed, Q8.8 sign-extended)
--   valid_out  : High when result_out is valid (same cycle as done)
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

-- -----------------------------------------------------------------------------
-- Entity Declaration
-- -----------------------------------------------------------------------------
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
        done       : out std_logic;                     -- Accumulation complete
        result_out : out fixed32_t;                     -- Final MAC result Q8.8 (32-bit)
        valid_out  : out std_logic                      -- result_out is valid
    );
end entity mac;

-- -----------------------------------------------------------------------------
-- Architecture
-- -----------------------------------------------------------------------------
architecture rtl of mac is

    -- -------------------------------------------------------------------------
    -- Internal Signals
    -- -------------------------------------------------------------------------

    -- 32-bit running accumulator; wide enough to hold the sum of up to 784
    -- Q8.8 products without overflow (max single product ≈ 128*128 = 16384,
    -- sum over 784 ≈ 12M which fits in 32 signed bits: max ~2.1 billion).
    signal accumulator : fixed32_t := (others => '0');

    -- Latched bias value registered on the 'start' pulse.
    -- Stored as 32-bit (sign-extended from 16-bit Q8.8) for accumulator addition.
    signal bias_latched : fixed32_t := (others => '0');

    -- Internal copy of done flag
    signal done_i     : std_logic := '0';

    -- Tracks whether we are in an active accumulation sequence
    signal active     : std_logic := '0';

    -- Delayed 'en' to detect falling edge (end-of-stream)
    signal en_prev    : std_logic := '0';

begin

    -- =========================================================================
    -- MAC Accumulation Process
    --   Triggered on rising clock edge.
    --   Priority (highest to lowest):
    --     1. Asynchronous reset (rst_n='0')
    --     2. Start pulse: clear accumulator, latch bias, mark active
    --     3. Valid data: compute product, accumulate
    --     4. End of stream: add bias, assert done
    -- =========================================================================
    mac_proc : process(clk, rst_n)
        variable product : fixed32_t;   -- Temporary product result
    begin
        if rst_n = '0' then
            -- ----------------------------------------------------------------
            -- Asynchronous Reset: clear all registers
            -- ----------------------------------------------------------------
            accumulator  <= (others => '0');
            bias_latched <= (others => '0');
            done_i       <= '0';
            valid_out    <= '0';
            result_out   <= (others => '0');
            active       <= '0';
            en_prev      <= '0';

        elsif rising_edge(clk) then

            -- Default: clear one-cycle pulses
            done_i    <= '0';
            valid_out <= '0';

            -- Remember previous 'en' for falling-edge detection
            en_prev <= en;

            -- ----------------------------------------------------------------
            -- START pulse: initialize a new dot-product computation
            --   - Clear the accumulator to zero
            --   - Latch the bias (sign-extended to 32 bits for later addition)
            --   - Mark the unit as active so we track incoming data
            -- ----------------------------------------------------------------
            if start = '1' then
                accumulator  <= (others => '0');
                -- Sign-extend the 16-bit bias to 32 bits for accumulation
                bias_latched <= resize(bias_in, 32);
                active       <= '1';
                done_i       <= '0';

            -- ----------------------------------------------------------------
            -- ACCUMULATION: process one data×weight pair per clock
            --   en='1' AND valid_in='1' → compute product and add to accumulator
            --   The product uses fp_mult which: multiplies 16×16→32, then
            --   arithmetic-shifts right by 8 to give Q8.8 in 32 bits.
            -- ----------------------------------------------------------------
            elsif en = '1' and valid_in = '1' and active = '1' then
                product     := fp_mult(data_in, weight_in);
                accumulator <= fp_add(accumulator, product);

            -- ----------------------------------------------------------------
            -- END OF STREAM: detected when 'en' falls ('en' was '1' last
            --   cycle but is '0' this cycle) while the MAC is active.
            --   Add the latched bias and present the result.
            -- ----------------------------------------------------------------
            elsif en = '0' and en_prev = '1' and active = '1' then
                -- Add bias to final accumulated value
                accumulator <= fp_add(accumulator, bias_latched);
                done_i      <= '1';
                valid_out   <= '1';
                active      <= '0';
                -- result_out will be updated next cycle with bias included;
                -- we present result one cycle later to let the adder settle.
                -- (For registered output, we register result on the same edge)
                result_out  <= fp_add(accumulator, bias_latched);
            end if;
        end if;
    end process mac_proc;

    -- Drive done output from internal signal
    done <= done_i;

end architecture rtl;
