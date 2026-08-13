-- =============================================================================
-- File        : fixed_point_opt_pkg.vhd
-- Project     : MLP Hardware Accelerator - 8-Bit Optimal Quantisation (Bonus 3)
-- Description : Fixed-point arithmetic package for 8-bit Q4.4 weights and 16-bit Q8.8 activations.
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;

package fixed_point_opt_pkg is

    constant INPUT_SIZE   : integer := 784;
    constant HIDDEN_SIZE  : integer := 16;
    constant OUTPUT_SIZE  : integer := 10;

    subtype fixed8_t  is signed(7 downto 0);   -- Q4.4 (1 sign + 3 int + 4 frac)
    subtype fixed16_t is signed(15 downto 0);  -- Q8.8 (1 sign + 7 int + 8 frac)
    subtype fixed32_t is signed(31 downto 0);  -- 32-bit Accumulator

    -- Mixed-precision multiplication: 16-bit Q8.8 * 8-bit Q4.4 -> 32-bit Q8.8
    function fp_mult_mixed(a : fixed16_t; w : fixed8_t) return fixed32_t;
    function fp_add(a : fixed32_t; b : fixed32_t) return fixed32_t;
    function fp_relu(a : fixed32_t) return fixed16_t;
    function fp_saturate16(a : fixed32_t) return fixed16_t;

end package fixed_point_opt_pkg;

package body fixed_point_opt_pkg is

    function fp_mult_mixed(a : fixed16_t; w : fixed8_t) return fixed32_t is
        variable mult24 : signed(23 downto 0);
        variable res32  : signed(31 downto 0);
    begin
        -- a: Q8.8 (8 fractional bits), w: Q4.4 (4 fractional bits)
        -- mult24: Q12.12 (12 fractional bits)
        -- Shift right by 4 to get Q8.8 result in 32-bit container
        mult24 := a * w;
        res32  := resize(shift_right(mult24, 4), 32);
        return res32;
    end function fp_mult_mixed;

    function fp_add(a : fixed32_t; b : fixed32_t) return fixed32_t is
    begin
        return a + b;
    end function fp_add;

    function fp_relu(a : fixed32_t) return fixed16_t is
    begin
        if a < 0 then
            return to_signed(0, 16);
        elsif a > 32767 then
            return to_signed(32767, 16);
        else
            return resize(a, 16);
        end if;
    end function fp_relu;

    function fp_saturate16(a : fixed32_t) return fixed16_t is
    begin
        if a > 32767 then
            return to_signed(32767, 16);
        elsif a < -32768 then
            return to_signed(-32768, 16);
        else
            return resize(a, 16);
        end if;
    end function fp_saturate16;

end package body fixed_point_opt_pkg;
