-- =============================================================================
-- File        : neuron.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Single neuron with streaming input interface.
--
--   Implements one fully-connected neuron using a streaming interface:
--   one input pixel (activation) arrives per clock cycle together with the
--   corresponding weight fetched from ROM by the caller.  After N_INPUTS
--   cycles the bias is added and (optionally) ReLU is applied.
--
--   Operation:
--     result = ReLU( Σ_{i=0}^{N_INPUTS-1}(pixel_in[i] × weight_in[i]) + bias )
--   If APPLY_RELU=false the raw MAC result is sign-extended to 16 bits
--   (useful for the output layer where softmax or argmax follows).
--
--   Streaming Protocol:
--     - Assert 'start' for one cycle to initialize the neuron.
--     - For each input, assert 'pixel_valid'='1' and supply 'pixel_in' and
--       'weight_in' on the same cycle.
--     - 'weight_addr' is driven by the neuron and increments each valid cycle
--       so the caller (controller/layer) can feed it to the weight ROM.
--     - After N_INPUTS valid inputs, lower 'pixel_valid' (or let 'en' fall).
--     - The neuron asserts 'done' one cycle later and holds 'result_out' valid.
--
-- Generics:
--   N_INPUTS   : Number of inputs to this neuron (784 for hidden, 16 for output)
--   APPLY_RELU : When true, apply ReLU activation; when false output raw value
--
-- Ports:
--   clk         : System clock (rising edge)
--   rst_n       : Active-low asynchronous reset
--   start       : One-cycle pulse to begin a new inference for this neuron
--   en          : Enable (must be high while streaming; pulled low after last input)
--   pixel_in    : Input activation (Q8.8, 16-bit signed)
--   weight_in   : Corresponding weight from ROM (Q8.8, 16-bit signed)
--   bias_in     : Bias for this neuron (Q8.8, 16-bit signed)
--   pixel_valid : Indicates pixel_in and weight_in are valid this cycle
--   weight_addr : Output: current weight ROM address (driven by this neuron)
--   done        : Asserted for one cycle when result_out is valid
--   result_out  : Neuron output (Q8.8, 16-bit signed)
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
entity neuron is
    generic (
        N_INPUTS   : integer := INPUT_SIZE;  -- Number of inputs (default: 784)
        APPLY_RELU : boolean := true         -- Apply ReLU after MAC
    );
    port (
        clk         : in  std_logic;
        rst_n       : in  std_logic;
        start       : in  std_logic;                     -- Start new neuron computation
        en          : in  std_logic;                     -- Enable streaming
        pixel_in    : in  fixed16_t;                     -- Input activation Q8.8
        weight_in   : in  fixed16_t;                     -- Weight from ROM Q8.8
        bias_in     : in  fixed16_t;                     -- Bias Q8.8
        pixel_valid : in  std_logic;                     -- pixel_in/weight_in valid
        weight_addr : out unsigned(13 downto 0);         -- ROM address for weights
        done        : out std_logic;                     -- Computation complete
        result_out  : out fixed16_t                      -- Neuron output Q8.8
    );
end entity neuron;

-- -----------------------------------------------------------------------------
-- Architecture
-- -----------------------------------------------------------------------------
architecture rtl of neuron is

    -- -------------------------------------------------------------------------
    -- Component Declarations
    -- -------------------------------------------------------------------------
    component mac is
        port (
            clk        : in  std_logic;
            rst_n      : in  std_logic;
            en         : in  std_logic;
            data_in    : in  fixed16_t;
            weight_in  : in  fixed16_t;
            bias_in    : in  fixed16_t;
            valid_in   : in  std_logic;
            start      : in  std_logic;
            done       : out std_logic;
            result_out : out fixed32_t;
            valid_out  : out std_logic
        );
    end component mac;

    component relu is
        port (
            data_in  : in  fixed32_t;
            data_out : out fixed16_t
        );
    end component relu;

    -- -------------------------------------------------------------------------
    -- Internal Signals
    -- -------------------------------------------------------------------------

    -- Weight address counter: counts up to N_INPUTS-1 as pixels arrive
    signal addr_counter : unsigned(13 downto 0) := (others => '0');

    -- MAC control and output signals
    signal mac_done    : std_logic;
    signal mac_valid   : std_logic;
    signal mac_result  : fixed32_t;

    -- ReLU output (16-bit Q8.8)
    signal relu_out    : fixed16_t;

    -- Registered 'done' output
    signal done_r      : std_logic := '0';

begin

    -- =========================================================================
    -- MAC Unit Instantiation
    --   The MAC receives each pixel-weight pair as it streams in.
    --   'en' drives the MAC enable; 'start' resets its accumulator.
    --   'pixel_valid' is forwarded as 'valid_in'.
    -- =========================================================================
    u_mac : mac
        port map (
            clk        => clk,
            rst_n      => rst_n,
            en         => en,
            data_in    => pixel_in,
            weight_in  => weight_in,
            bias_in    => bias_in,
            valid_in   => pixel_valid,
            start      => start,
            done       => mac_done,
            result_out => mac_result,
            valid_out  => mac_valid
        );

    -- =========================================================================
    -- ReLU Instantiation
    --   Always instantiated; if APPLY_RELU=false the raw mac_result is used
    --   directly in the output mux below. This avoids conditional generates
    --   that may differ between tool versions.
    -- =========================================================================
    u_relu : relu
        port map (
            data_in  => mac_result,
            data_out => relu_out
        );

    -- =========================================================================
    -- Weight Address Counter Process
    --   Resets to 0 on 'start', increments by 1 each cycle that 'pixel_valid'
    --   is asserted and 'en' is high. This address is driven to the weight ROM.
    -- =========================================================================
    addr_proc : process(clk, rst_n)
    begin
        if rst_n = '0' then
            addr_counter <= (others => '0');
        elsif rising_edge(clk) then
            if start = '1' then
                -- New neuron computation: reset address to 0
                addr_counter <= (others => '0');
            elsif en = '1' and pixel_valid = '1' then
                -- Advance to the next weight address
                addr_counter <= addr_counter + 1;
            end if;
        end if;
    end process addr_proc;

    -- =========================================================================
    -- Output Selection and Done Registration
    --   When the MAC asserts 'done' (mac_done), select the appropriate output:
    --     APPLY_RELU=true  → use relu_out (16-bit after ReLU+saturation)
    --     APPLY_RELU=false → truncate mac_result(15:0) directly (output layer)
    --
    --   Note: for the output layer, mac_result(15:0) is the Q8.8 value.
    --   No saturation is applied so the argmax can compare signed values.
    -- =========================================================================
    output_proc : process(clk, rst_n)
    begin
        if rst_n = '0' then
            result_out <= (others => '0');
            done_r     <= '0';
        elsif rising_edge(clk) then
            done_r <= '0';   -- Default: clear done each cycle

            if mac_done = '1' then
                done_r <= '1';

                if APPLY_RELU then
                    -- Hidden layer: ReLU output (already clipped to 16 bits)
                    result_out <= relu_out;
                else
                    -- Output layer: raw accumulator lower 16 bits (Q8.8)
                    -- Clip to signed 16 bits; the accumulator in Q8.8 for logit
                    -- values will not exceed [-128, 127] range for typical nets.
                    if mac_result > to_signed(INT16_MAX, 32) then
                        result_out <= to_signed(INT16_MAX, 16);
                    elsif mac_result < to_signed(INT16_MIN, 32) then
                        result_out <= to_signed(INT16_MIN, 16);
                    else
                        result_out <= mac_result(15 downto 0);
                    end if;
                end if;
            end if;
        end if;
    end process output_proc;

    -- Drive outputs
    weight_addr <= addr_counter;
    done        <= done_r;

end architecture rtl;
