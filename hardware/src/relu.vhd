-- =============================================================================
-- File        : relu.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Combinational ReLU activation with saturation.
--
--   Converts a 32-bit Q8.8 accumulator value into a 16-bit Q8.8 activation output:
--     1. data_in <  0          → data_out = 0       (ReLU clamp)
--     2. data_in >  32767      → data_out = 32767   (positive saturation)
--     3. 0 ≤ data_in ≤ 32767  → data_out = data_in(15 downto 0)
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity relu is
    port (
        data_in  : in  fixed32_t;                       -- 32-bit signed accumulator (Q8.8)
        data_out : out fixed16_t := (others => '0')     -- 16-bit signed Q8.8 after ReLU + saturation
    );
end entity relu;

architecture rtl of relu is
begin

    relu_comb : process(data_in)
    begin
        data_out <= fp_relu(data_in);
    end process relu_comb;

end architecture rtl;
