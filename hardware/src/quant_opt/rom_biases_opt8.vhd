-- =============================================================================
-- File        : rom_biases_opt8.vhd
-- Project     : MLP Accelerator - 8-Bit Optimal Quantisation (Bonus 3)
-- =============================================================================
library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_opt_pkg.all;

entity rom_biases_opt8 is
    port (
        clk      : in  std_logic;
        addr_in  : in  unsigned(4 downto 0);
        data_out : out fixed16_t
    );
end entity rom_biases_opt8;

architecture rtl of rom_biases_opt8 is
    constant ROM_DEPTH : integer := 26;
    type rom_t is array (0 to ROM_DEPTH - 1) of fixed16_t;
    constant ROM_DATA : rom_t := (
        to_signed(     4, 16),
        to_signed(     8, 16),
        to_signed(   -11, 16),
        to_signed(    11, 16),
        to_signed(     1, 16),
        to_signed(     3, 16),
        to_signed(   -19, 16),
        to_signed(    -2, 16),
        to_signed(    17, 16),
        to_signed(    -3, 16),
        to_signed(    -3, 16),
        to_signed(     0, 16),
        to_signed(    16, 16),
        to_signed(    -2, 16),
        to_signed(    -2, 16),
        to_signed(    21, 16),
        to_signed(    23, 16),
        to_signed(   -57, 16),
        to_signed(   -22, 16),
        to_signed(    60, 16),
        to_signed(    -4, 16),
        to_signed(    34, 16),
        to_signed(   -36, 16),
        to_signed(   -34, 16),
        to_signed(     5, 16),
        to_signed(    26, 16)
    );
begin
    process(clk)
    begin
        if rising_edge(clk) then
            if to_integer(addr_in) < ROM_DEPTH then
                data_out <= ROM_DATA(to_integer(addr_in));
            else
                data_out <= (others => '0');
            end if;
        end if;
    end process;
end architecture rtl;