-- =============================================================================
-- File        : rom_biases.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Read-Only Memory for neural network biases.
--
--   Contains biases for both layers:
--     Layer 0 (hidden) : 16 neurons → addresses 0 to 15
--     Layer 1 (output) : 10 neurons → addresses 16 to 25
--   Total: 26 entries
--
--   Address layout:
--     bias for hidden neuron n : addr = n         (n = 0..15)
--     bias for output neuron n : addr = 16 + n    (n = 0..9)
--
--   All biases are Q8.8 fixed-point (signed 16-bit).
--
--   NOTE: Replace ROM_DATA contents with actual trained biases from
--         software/weights/weights_fixed.hex (bias section) after running
--         the quantize.py script.
--
-- Ports:
--   clk      : System clock (registered read for BRAM inference)
--   addr_in  : 5-bit address (0 to 25)
--   data_out : 16-bit signed bias value (Q8.8)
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
entity rom_biases is
    port (
        clk      : in  std_logic;
        addr_in  : in  unsigned(4 downto 0);   -- 5-bit: covers 0..25
        data_out : out fixed16_t               -- Q8.8 bias output
    );
end entity rom_biases;

-- -----------------------------------------------------------------------------
-- Architecture
-- -----------------------------------------------------------------------------
architecture rtl of rom_biases is

    -- ROM depth: 16 hidden biases + 10 output biases
    constant ROM_DEPTH : integer := 26;

    -- ROM type: array of signed 16-bit words
    type ROM_TYPE is array (0 to ROM_DEPTH - 1) of fixed16_t;

    -- =========================================================================
    -- ROM Contents
    --   Pre-populated with placeholder random Q8.8 biases (seed=7, range ±0.1).
    --   Replace with actual quantized biases from the training pipeline.
    --
    --   Layout:
    --     [0  .. 15] : Hidden layer biases
    --     [16 .. 25] : Output layer biases
    -- =========================================================================

    constant ROM_DATA : ROM_TYPE := (
        to_signed(    -9, 16),  -- [0..15]: Hidden layer biases
        to_signed(   -18, 16),
        to_signed(     8, 16),
        to_signed(   -22, 16),
        to_signed(     2, 16),
        to_signed(    -7, 16),
        to_signed(   -23, 16),
        to_signed(     0, 16),
        to_signed(   -24, 16),
        to_signed(    -3, 16),
        to_signed(   -22, 16),
        to_signed(   -21, 16),
        to_signed(    -4, 16),
        to_signed(    17, 16),
        to_signed(   -19, 16),
        to_signed(   -14, 16),
        to_signed(     7, 16),  -- [16..25]: Output layer biases
        to_signed(    23, 16),
        to_signed(     4, 16),
        to_signed(    -5, 16),
        to_signed(    24, 16),
        to_signed(   -23, 16),
        to_signed(    18, 16),
        to_signed(   -11, 16),
        to_signed(   -18, 16),
        to_signed(   -20, 16)
    );

begin

    -- =========================================================================
    -- Registered Read Process
    -- =========================================================================
    read_proc : process(clk)
    begin
        if rising_edge(clk) then
            if to_integer(addr_in) < ROM_DEPTH then
                data_out <= ROM_DATA(to_integer(addr_in));
            else
                data_out <= (others => '0');
            end if;
        end if;
    end process read_proc;

end architecture rtl;
