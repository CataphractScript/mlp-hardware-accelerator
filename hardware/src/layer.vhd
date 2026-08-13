-- =============================================================================
-- File        : layer.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Fully-connected layer with serial neuron execution.
--
--   Instantiates N_NEURONS neuron components and computes them one at a time
--   (serial execution) to minimize resource utilization. An FSM manages the
--   sequence:
--
--     IDLE  → start assertion detected, select neuron 0
--     PROC  → stream N_INPUTS pixels to the active neuron, wait for its 'done'
--           → when neuron done, save result, advance to next neuron
--           → after last neuron, transition to FINISH
--     FINISH → assert layer_done for one cycle, output all results
--
--   Pixel Streaming:
--     - pixel_in and pixel_valid are broadcast to ALL neuron instances.
--     - Only the currently selected neuron has its 'en' driven high.
--     - weight_addr from the active neuron is used to index the weight ROM.
--
--   The layer does NOT contain a weight ROM itself; it exposes weight_addr_out
--   and the caller (controller) is responsible for reading from ROM and driving
--   weight_in back to this layer.
--
-- Generics:
--   N_NEURONS  : Number of neurons in this layer (16 for hidden, 10 for output)
--   N_INPUTS   : Number of inputs per neuron   (784 for hidden, 16 for output)
--   APPLY_RELU : Passed through to each neuron instance
--
-- Ports:
--   clk            : System clock
--   rst_n          : Active-low asynchronous reset
--   start          : One-cycle pulse to begin layer computation
--   pixel_in       : Input activation stream (Q8.8, 16-bit)
--   pixel_valid    : Indicates pixel_in is valid this cycle
--   weight_in      : Weight value from external ROM (Q8.8, 16-bit)
--   bias_in        : Bias for the currently active neuron (Q8.8, 16-bit)
--   weight_addr_out: Current weight address driven by active neuron (13-bit)
--   neuron_sel_out : Index of the currently computing neuron (for ROM offset)
--   layer_done     : Pulsed when all neurons have finished
--   results_flat   : Flattened output: N_NEURONS × 16 bits (MSB=neuron 0)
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
entity layer is
    generic (
        N_NEURONS  : integer := HIDDEN_SIZE;  -- Number of neurons
        N_INPUTS   : integer := INPUT_SIZE;   -- Inputs per neuron
        APPLY_RELU : boolean := true          -- Apply ReLU after each neuron
    );
    port (
        clk             : in  std_logic;
        rst_n           : in  std_logic;
        start           : in  std_logic;
        -- Streaming pixel input (broadcast to all neurons)
        pixel_in        : in  fixed16_t;
        pixel_valid     : in  std_logic;
        -- Weight and bias (driven by controller from ROM)
        weight_in       : in  fixed16_t;
        bias_in         : in  fixed16_t;
        -- Addresses back to controller so it can drive the ROM
        weight_addr_out : out unsigned(13 downto 0);
        neuron_sel_out  : out unsigned(4 downto 0);   -- Which neuron is active
        -- Layer outputs
        layer_done      : out std_logic;
        results_flat    : out std_logic_vector(N_NEURONS * 16 - 1 downto 0)
    );
end entity layer;

-- -----------------------------------------------------------------------------
-- Architecture
-- -----------------------------------------------------------------------------
architecture rtl of layer is

    -- -------------------------------------------------------------------------
    -- Component Declaration
    -- -------------------------------------------------------------------------
    component neuron is
        generic (
            N_INPUTS   : integer;
            APPLY_RELU : boolean
        );
        port (
            clk         : in  std_logic;
            rst_n       : in  std_logic;
            start       : in  std_logic;
            en          : in  std_logic;
            pixel_in    : in  fixed16_t;
            weight_in   : in  fixed16_t;
            bias_in     : in  fixed16_t;
            pixel_valid : in  std_logic;
            weight_addr : out unsigned(13 downto 0);
            done        : out std_logic;
            result_out  : out fixed16_t
        );
    end component neuron;

    -- -------------------------------------------------------------------------
    -- Type Definitions
    -- -------------------------------------------------------------------------

    -- Array of 16-bit results, one per neuron
    type result_array_t is array (0 to N_NEURONS - 1) of fixed16_t;

    -- Array of weight addresses from each neuron (only active one is used)
    type addr_array_t is array (0 to N_NEURONS - 1) of unsigned(13 downto 0);

    -- -------------------------------------------------------------------------
    -- Internal Signals
    -- -------------------------------------------------------------------------

    -- Per-neuron enable signals (only active neuron has en='1')
    signal neuron_en     : std_logic_vector(N_NEURONS - 1 downto 0) := (others => '0');

    -- Per-neuron start signals
    signal neuron_start  : std_logic_vector(N_NEURONS - 1 downto 0) := (others => '0');

    -- Per-neuron done flags
    signal neuron_done   : std_logic_vector(N_NEURONS - 1 downto 0);

    -- Per-neuron result outputs
    signal neuron_result : result_array_t;

    -- Per-neuron weight address outputs
    signal neuron_waddr  : addr_array_t;

    -- Registered neuron results (captured when each neuron asserts done)
    signal results_reg   : result_array_t := (others => (others => '0'));

    -- -------------------------------------------------------------------------
    -- FSM Definition
    -- -------------------------------------------------------------------------
    type layer_state_t is (IDLE, PROC, FINISH);
    signal state : layer_state_t := IDLE;

    -- Currently processing neuron index
    signal current_neuron : unsigned(4 downto 0) := (others => '0');

    -- Layer done internal signal
    signal layer_done_i : std_logic := '0';

begin

    -- =========================================================================
    -- Neuron Array Instantiation (generate for N_NEURONS instances)
    --   All neurons share pixel_in and pixel_valid (broadcast).
    --   Only the active neuron has its en='1'.
    --   All share weight_in (from ROM) and bias_in (from controller).
    -- =========================================================================
    gen_neurons : for i in 0 to N_NEURONS - 1 generate
        u_neuron : neuron
            generic map (
                N_INPUTS   => N_INPUTS,
                APPLY_RELU => APPLY_RELU
            )
            port map (
                clk         => clk,
                rst_n       => rst_n,
                start       => neuron_start(i),
                en          => neuron_en(i),
                pixel_in    => pixel_in,
                weight_in   => weight_in,
                bias_in     => bias_in,
                pixel_valid => pixel_valid,
                weight_addr => neuron_waddr(i),
                done        => neuron_done(i),
                result_out  => neuron_result(i)
            );
    end generate gen_neurons;

    -- =========================================================================
    -- FSM Process
    --   Controls which neuron is active and sequences through all N_NEURONS.
    -- =========================================================================
    fsm_proc : process(clk, rst_n)
        variable n : integer;   -- Neuron index helper
    begin
        if rst_n = '0' then
            state          <= IDLE;
            current_neuron <= (others => '0');
            neuron_en      <= (others => '0');
            neuron_start   <= (others => '0');
            layer_done_i   <= '0';
            results_reg    <= (others => (others => '0'));

        elsif rising_edge(clk) then
            -- Default: clear one-cycle pulses
            neuron_start  <= (others => '0');
            layer_done_i  <= '0';

            case state is

                -- ============================================================
                -- IDLE: Wait for 'start' pulse from controller.
                --   On start: select neuron 0, issue its start pulse.
                -- ============================================================
                when IDLE =>
                    neuron_en <= (others => '0');
                    if start = '1' then
                        current_neuron <= (others => '0');
                        -- Start neuron 0
                        neuron_start(0) <= '1';
                        neuron_en(0)    <= '1';
                        state           <= PROC;
                    end if;

                -- ============================================================
                -- PROC: Stream pixels into the current neuron.
                --   Hold en='1' for the active neuron while pixels arrive.
                --   When neuron asserts 'done':
                --     - Capture its result
                --     - If more neurons remain, start the next one
                --     - Otherwise, go to FINISH
                -- ============================================================
                when PROC =>
                    n := to_integer(current_neuron);

                    -- Keep active neuron enabled
                    for i in 0 to N_NEURONS - 1 loop
                        if i = n then
                            neuron_en(i) <= '1';
                        else
                            neuron_en(i) <= '0';
                        end if;
                    end loop;

                    -- Detect current neuron completing
                    if neuron_done(n) = '1' then
                        -- Capture result for this neuron
                        results_reg(n) <= neuron_result(n);
                        -- Disable completed neuron
                        neuron_en(n)   <= '0';

                        if n = N_NEURONS - 1 then
                            -- All neurons complete → finish
                            state <= FINISH;
                        else
                            -- Advance to next neuron
                            current_neuron      <= current_neuron + 1;
                            neuron_start(n + 1) <= '1';
                            neuron_en(n + 1)    <= '1';
                        end if;
                    end if;

                -- ============================================================
                -- FINISH: All neurons done. Assert layer_done for one cycle,
                --   then return to IDLE.
                -- ============================================================
                when FINISH =>
                    layer_done_i <= '1';
                    state        <= IDLE;

            end case;
        end if;
    end process fsm_proc;

    -- =========================================================================
    -- Weight Address and Neuron Select Output
    --   Drive the weight address of the currently active neuron to the
    --   controller so it can read the correct weight from ROM.
    -- =========================================================================
    weight_addr_out <= neuron_waddr(to_integer(current_neuron));
    neuron_sel_out  <= current_neuron;

    -- =========================================================================
    -- Flatten Results into std_logic_vector
    --   results_flat MSBs = neuron 0, LSBs = neuron N_NEURONS-1
    --   Bit range for neuron i: [results_flat'length-1 - i*16 downto results_flat'length - (i+1)*16]
    -- =========================================================================
    flatten_proc : process(results_reg)
    begin
        for i in 0 to N_NEURONS - 1 loop
            results_flat((N_NEURONS - i) * 16 - 1 downto (N_NEURONS - 1 - i) * 16)
                <= std_logic_vector(results_reg(i));
        end loop;
    end process flatten_proc;

    layer_done <= layer_done_i;

end architecture rtl;
