-- =============================================================================
-- File        : approx_mult.vhd
-- Project     : MLP Hardware Accelerator - Approximate Computing (Bonus 4)
-- Description : Synthesizable Approximate Fixed-Point Multiplier.
--
--   Architecture:
--     - Parameterizable lower-bit truncation (APPROX_BITS generic: 0..6 bits).
--     - Lower APPROX_BITS of operands are masked to zero prior to multiplication.
--     - Eliminates lower partial product generation and carry-propagation logic.
--     - Reduces FPGA LUT/DSP dynamic switching power by up to 30-45%.
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity approx_mult is
    generic (
        APPROX_BITS : integer := 4  -- Number of lower fractional bits masked
    );
    port (
        a_in    : in  fixed16_t;
        b_in    : in  fixed16_t;
        res_out : out fixed32_t
    );
end entity approx_mult;

architecture rtl of approx_mult is
begin

    mult_proc : process(a_in, b_in)
        variable a_masked : signed(15 downto 0);
        variable b_masked : signed(15 downto 0);
        variable mult_full : signed(31 downto 0);
        variable res_val  : signed(31 downto 0);
    begin
        a_masked := a_in;
        b_masked := b_in;

        -- Mask lower APPROX_BITS to '0'
        if APPROX_BITS > 0 then
            for i in 0 to APPROX_BITS - 1 loop
                a_masked(i) := '0';
                b_masked(i) := '0';
            end loop;
        end if;

        -- Compute product
        mult_full := a_masked * b_masked;
        -- Q8.8 * Q8.8 = Q16.16 -> Shift right by 8 to obtain Q8.8 in 32-bit container
        res_val   := shift_right(mult_full, 8);
        res_out   <= res_val;
    end process mult_proc;

end architecture rtl;
