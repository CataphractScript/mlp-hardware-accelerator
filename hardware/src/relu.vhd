-- =============================================================================
-- File        : relu.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Combinational ReLU activation with saturation.
--
--   Converts a 32-bit Q8.8 accumulator value (sign-extended) into a 16-bit
--   Q8.8 activation output with the following rules:
--
--     1. data_in <  0          → data_out = 0       (ReLU clamp)
--     2. data_in >  32767      → data_out = 32767   (positive saturation)
--     3. 0 ≤ data_in ≤ 32767  → data_out = data_in(15 downto 0)
--
--   The accumulator holds a Q8.8 value sign-extended to 32 bits. The valid
--   Q8.8 result lives in bits [15:0]; bits [31:16] are sign extension.
--   Saturation threshold 32767 = 0x7FFF corresponds to ≈127.996 in Q8.8,
--   which is the maximum positive value a signed 16-bit integer can hold.
--
-- This module is purely combinational (no clock, no registers).
--
-- Ports:
--   data_in  : 32-bit signed accumulator value (Q8.8 sign-extended)
--   data_out : 16-bit signed Q8.8 ReLU output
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
entity relu is
    port (
        data_in  : in  fixed32_t;   -- 32-bit signed accumulator (Q8.8)
        data_out : out fixed16_t    -- 16-bit signed Q8.8 after ReLU
    );
end entity relu;

-- -----------------------------------------------------------------------------
-- Architecture
-- -----------------------------------------------------------------------------
architecture rtl of relu is
begin

    -- =========================================================================
    -- ReLU with Saturation (Combinational)
    --
    --   Case analysis on the 32-bit signed accumulator:
    --
    --   NEGATIVE  : data_in(31)='1' (MSB is sign bit)
    --               → Output 0 (ReLU rectification)
    --
    --   OVERFLOW  : data_in > INT16_MAX (32767 raw = 127.996 in Q8.8)
    --               This happens when bits [31:15] are NOT all zeros,
    --               i.e. the value exceeds what 16 signed bits can hold.
    --               → Saturate output to 32767
    --
    --   IN-RANGE  : 0 ≤ data_in ≤ 32767
    --               → Pass through lower 16 bits as the Q8.8 result.
    --               Bits [15:0] of the accumulator ARE the Q8.8 value.
    --
    -- =========================================================================
    relu_comb : process(data_in)
    begin
        if data_in < 0 then
            -- ----------------------------------------------------------------
            -- ReLU: clamp all negative values to zero
            -- ----------------------------------------------------------------
            data_out <= (others => '0');

        elsif data_in > to_signed(INT16_MAX, 32) then
            -- ----------------------------------------------------------------
            -- Saturation: clamp to maximum representable Q8.8 value
            -- INT16_MAX = 32767 = 0x7FFF
            -- In Q8.8 this represents +127.99609375
            -- ----------------------------------------------------------------
            data_out <= to_signed(INT16_MAX, 16);

        else
            -- ----------------------------------------------------------------
            -- In-range: extract the 16 LSBs which hold the valid Q8.8 result.
            -- The accumulator is already in Q8.8 (shift was done in fp_mult),
            -- so bits[15:0] carry the result directly.
            -- ----------------------------------------------------------------
            data_out <= data_in(15 downto 0);

        end if;
    end process relu_comb;

end architecture rtl;
