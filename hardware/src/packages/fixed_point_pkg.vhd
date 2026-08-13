-- =============================================================================
-- File        : fixed_point_pkg.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Package defining Q8.8 fixed-point types, constants, and
--               arithmetic helper functions used throughout the design.
--
-- Q8.8 format: 16-bit signed integer where the 8 MSBs represent the integer
-- part and the 8 LSBs represent the fractional part.
--   Value = raw_integer / 256
--   Range : [-128.0, 127.996..] (approximately)
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;

package fixed_point_pkg is

    -- -------------------------------------------------------------------------
    -- Type Definitions
    -- -------------------------------------------------------------------------

    -- 16-bit signed fixed-point: used for weights, biases, activations (Q8.8)
    subtype fixed16_t is signed(15 downto 0);

    -- 32-bit signed fixed-point: used for accumulator (product of two Q8.8
    -- numbers is Q16.16 before shifting, or Q8.8 after shifting right by 8)
    subtype fixed32_t is signed(31 downto 0);

    -- -------------------------------------------------------------------------
    -- Network Architecture Constants
    -- -------------------------------------------------------------------------

    -- Number of input features (MNIST image pixels: 28×28 = 784)
    constant INPUT_SIZE  : integer := 784;

    -- Number of neurons in the hidden layer
    constant HIDDEN_SIZE : integer := 16;

    -- Number of neurons in the output layer (10 digit classes)
    constant OUTPUT_SIZE : integer := 10;

    -- -------------------------------------------------------------------------
    -- Fixed-Point Format Constants
    -- -------------------------------------------------------------------------

    -- Number of fractional bits in Q8.8 representation
    constant FRAC_BITS : integer := 8;

    -- Scale factor: 2^FRAC_BITS = 256
    -- To convert a real value R to Q8.8: raw = round(R * SCALE)
    constant SCALE : integer := 256;   -- 2^8

    -- Maximum representable positive value in a signed 16-bit word
    constant INT16_MAX : integer := 32767;   -- 2^15 - 1

    -- Minimum representable value in a signed 16-bit word
    constant INT16_MIN : integer := -32768;  -- -2^15

    -- -------------------------------------------------------------------------
    -- Fixed-Point Arithmetic Functions
    -- -------------------------------------------------------------------------

    -- fp_mult : Multiply two Q8.8 values and return a Q8.8 result in 32 bits.
    --   Internally: a * b produces a Q16.16 result (32-bit product).
    --   We right-shift by FRAC_BITS (8) to realign to Q8.8, keeping full
    --   32-bit width so the caller's accumulator does not overflow prematurely.
    --
    --   Parameters:
    --     a, b : Q8.8 operands (16-bit signed)
    --   Returns:
    --     32-bit signed value in Q8.8 format (upper bits are sign extension)
    function fp_mult(a : fixed16_t; b : fixed16_t) return fixed32_t;

    -- fp_add : Add two 32-bit fixed-point accumulator values.
    --   Both operands must be in the same Q8.8 format (no realignment needed).
    --
    --   Parameters:
    --     a, b : 32-bit signed Q8.8 values
    --   Returns:
    --     32-bit signed sum
    function fp_add(a : fixed32_t; b : fixed32_t) return fixed32_t;

    -- fp_relu : ReLU activation with saturation, for converting the 32-bit
    --   accumulator back to a 16-bit Q8.8 activation output.
    --
    --   Rules:
    --     - If a < 0       → return 0
    --     - If a > INT16_MAX (as Q8.8, i.e. raw > 32767) → saturate to 32767
    --     - Else           → return a(23 downto 8) truncated to 16 bits
    --       (bits 23..8 represent the integer portion after the Q16.16 result
    --        has already been shifted by 8 in fp_mult; alternatively, if the
    --        accumulator is already in Q8.8 within 32 bits then bits 15..0)
    --
    --   Note: The accumulator holds a Q8.8 value sign-extended to 32 bits.
    --   The lower 16 bits (15 downto 0) carry the Q8.8 result directly.
    --
    --   Parameters:
    --     a : 32-bit signed accumulator value (Q8.8, sign-extended)
    --   Returns:
    --     16-bit signed Q8.8 activation value after ReLU + saturation
    function fp_relu(a : fixed32_t) return fixed16_t;

end package fixed_point_pkg;

-- =============================================================================
-- Package Body
-- =============================================================================
package body fixed_point_pkg is

    -- -------------------------------------------------------------------------
    -- fp_mult Implementation
    -- -------------------------------------------------------------------------
    function fp_mult(a : fixed16_t; b : fixed16_t) return fixed32_t is
        variable product : signed(31 downto 0);  -- full 32-bit product (Q16.16)
        variable result  : fixed32_t;
    begin
        -- Step 1: Compute the full-precision 16×16 product.
        --   IEEE numeric_std: signed * signed → signed of (a'length + b'length) bits.
        --   We must resize both to 32 bits first to capture the result safely,
        --   OR use the natural 32-bit product and shift.
        product := a * b;   -- 16-bit × 16-bit = 32-bit result in VHDL numeric_std

        -- Step 2: Arithmetic right shift by FRAC_BITS to realign from Q16.16
        --   back to Q8.8 (sign bit is preserved by 'shift_right').
        result := shift_right(product, FRAC_BITS);

        return result;
    end function fp_mult;

    -- -------------------------------------------------------------------------
    -- fp_add Implementation
    -- -------------------------------------------------------------------------
    function fp_add(a : fixed32_t; b : fixed32_t) return fixed32_t is
    begin
        -- Simple signed addition; overflow is the caller's responsibility.
        -- In practice the accumulator is wide enough (32-bit) to handle
        -- the sum of 784 Q8.8 products without overflow.
        return a + b;
    end function fp_add;

    -- -------------------------------------------------------------------------
    -- fp_relu Implementation
    -- -------------------------------------------------------------------------
    function fp_relu(a : fixed32_t) return fixed16_t is
        variable result : fixed16_t;
    begin
        if a < 0 then
            -- Negative input: ReLU clamps to zero
            result := (others => '0');

        elsif a > to_signed(INT16_MAX, 32) then
            -- Positive overflow: saturate to maximum Q8.8 representable value
            result := to_signed(INT16_MAX, 16);

        else
            -- In-range: extract lower 16 bits.
            -- The accumulator after fp_mult + accumulation holds the result in
            -- Q8.8 format sign-extended to 32 bits, so bits 15..0 are the
            -- Q8.8 value.
            result := a(15 downto 0);
        end if;

        return result;
    end function fp_relu;

end package body fixed_point_pkg;
