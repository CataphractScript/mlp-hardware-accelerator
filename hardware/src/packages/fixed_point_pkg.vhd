-- =============================================================================
-- File        : fixed_point_pkg.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Package defining Q8.8 fixed-point types, constants, array types,
--               and arithmetic helper functions used throughout the design.
--
-- Q8.8 format: 16-bit signed integer where the 8 MSBs represent the integer
-- part and the 8 LSBs represent the fractional part.
--   Value = raw_integer / 256
--   Range : [-128.0, 127.99609375]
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

    -- 32-bit signed fixed-point: used for accumulator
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
    -- Array Type Definitions for Layer Interfaces and Parallel Processing
    -- -------------------------------------------------------------------------
    type fixed16_array_hidden_t is array (0 to HIDDEN_SIZE - 1) of fixed16_t;
    type fixed16_array_output_t is array (0 to OUTPUT_SIZE - 1) of fixed16_t;
    type fixed32_array_hidden_t is array (0 to HIDDEN_SIZE - 1) of fixed32_t;
    type fixed32_array_output_t is array (0 to OUTPUT_SIZE - 1) of fixed32_t;

    -- -------------------------------------------------------------------------
    -- Fixed-Point Format Constants
    -- -------------------------------------------------------------------------

    -- Number of fractional bits in Q8.8 representation
    constant FRAC_BITS : integer := 8;

    -- Scale factor: 2^FRAC_BITS = 256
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
    --   We right-shift by FRAC_BITS (8) to realign to Q8.8.
    function fp_mult(a : fixed16_t; b : fixed16_t) return fixed32_t;

    -- fp_add : Add two 32-bit fixed-point accumulator values.
    function fp_add(a : fixed32_t; b : fixed32_t) return fixed32_t;

    -- fp_relu : ReLU activation with saturation for 32-bit accumulator -> 16-bit Q8.8
    function fp_relu(a : fixed32_t) return fixed16_t;

    -- fp_saturate16 : Saturate 32-bit signed value into signed 16-bit range
    function fp_saturate16(a : fixed32_t) return fixed16_t;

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
        product := a * b;   -- 16-bit x 16-bit = 32-bit signed
        result  := shift_right(product, FRAC_BITS);
        return result;
    end function fp_mult;

    -- -------------------------------------------------------------------------
    -- fp_add Implementation
    -- -------------------------------------------------------------------------
    function fp_add(a : fixed32_t; b : fixed32_t) return fixed32_t is
    begin
        return a + b;
    end function fp_add;

    -- -------------------------------------------------------------------------
    -- fp_relu Implementation
    -- -------------------------------------------------------------------------
    function fp_relu(a : fixed32_t) return fixed16_t is
        variable result : fixed16_t;
    begin
        if a < 0 then
            result := (others => '0');
        elsif a > to_signed(INT16_MAX, 32) then
            result := to_signed(INT16_MAX, 16);
        else
            result := a(15 downto 0);
        end if;
        return result;
    end function fp_relu;

    -- -------------------------------------------------------------------------
    -- fp_saturate16 Implementation
    -- -------------------------------------------------------------------------
    function fp_saturate16(a : fixed32_t) return fixed16_t is
    begin
        if a > to_signed(INT16_MAX, 32) then
            return to_signed(INT16_MAX, 16);
        elsif a < to_signed(INT16_MIN, 32) then
            return to_signed(INT16_MIN, 16);
        else
            return a(15 downto 0);
        end if;
    end function fp_saturate16;

end package body fixed_point_pkg;
