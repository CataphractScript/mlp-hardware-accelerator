-- =============================================================================
-- File        : controller.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Top-level inference controller FSM.
--
--   Orchestrates a complete forward pass through the MLP:
--     784 inputs → 16 hidden neurons (ReLU) → 10 output neurons → argmax
--
--   Architecture Overview:
--     - One shared MAC unit per layer (area-efficient serial execution).
--     - Hidden layer neurons computed one at a time (current_neuron counter).
--     - Output layer neurons computed one at a time after hidden layer.
--     - Weight ROM and Bias ROM addressed by the FSM based on current neuron
--       index and pixel counter.
--     - Argmax performed in ARGMAX state over the 10 output logits.
--
--   FSM States:
--     IDLE        : Waiting for start_inference pulse.
--     LOAD_HIDDEN : Streams 784 pixels to the hidden layer MAC for one neuron.
--                   Repeats for all 16 hidden neurons sequentially.
--     WAIT_HIDDEN : Waits for MAC to finish (done pulse after en falls).
--     SAVE_HIDDEN : Latches hidden neuron result, advances to next neuron
--                   or transitions to output layer processing.
--     LOAD_OUTPUT : Streams 16 hidden-layer activations to output MAC.
--                   Repeats for all 10 output neurons sequentially.
--     WAIT_OUTPUT : Waits for output neuron MAC to finish.
--     SAVE_OUTPUT : Latches output neuron result, advances or goes to ARGMAX.
--     ARGMAX      : Finds the maximum logit among 10 output values.
--     DONE_STATE  : Asserts inference_done for one cycle, returns to IDLE.
--
--   Weight ROM Addressing:
--     Hidden layer, neuron n, input i: addr = n*784 + i
--     Output layer, neuron n, input i: addr = 16*784 + n*16 + i
--
--   Bias ROM Addressing:
--     Hidden neuron n : addr = n
--     Output neuron n : addr = 16 + n
--
-- Ports:
--   clk                : System clock
--   rst_n              : Active-low asynchronous reset
--   start_inference    : Pulse to begin one inference pass
--   pixel_stream_in    : Q8.8 pixel values (streamed 784 at a time)
--   pixel_stream_valid : Handshake: pixel_stream_in is valid this cycle
--   inference_done     : Pulses when predicted_class is valid
--   predicted_class    : 4-bit index of the winning output neuron (0–9)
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
entity controller is
    port (
        clk                : in  std_logic;
        rst_n              : in  std_logic;
        start_inference    : in  std_logic;
        pixel_stream_in    : in  fixed16_t;
        pixel_stream_valid : in  std_logic;
        inference_done     : out std_logic;
        predicted_class    : out unsigned(3 downto 0)
    );
end entity controller;

-- -----------------------------------------------------------------------------
-- Architecture
-- -----------------------------------------------------------------------------
architecture rtl of controller is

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

    component rom_weights is
        generic (ROM_FILE : string := "../../software/weights/weights_fixed.hex");
        port (
            clk      : in  std_logic;
            addr_in  : in  unsigned(13 downto 0);
            data_out : out fixed16_t
        );
    end component rom_weights;

    component rom_biases is
        port (
            clk      : in  std_logic;
            addr_in  : in  unsigned(4 downto 0);
            data_out : out fixed16_t
        );
    end component rom_biases;

    -- -------------------------------------------------------------------------
    -- FSM State Type
    -- -------------------------------------------------------------------------
    type fsm_state_t is (
        IDLE,           -- Waiting for start_inference or pixel_stream_valid
        BUFFER_INPUT,   -- Buffer 784 input pixels into internal array
        LOAD_HIDDEN,    -- Stream 784 pixels from input_buffer to hidden MAC
        WAIT_HIDDEN,    -- Wait for hidden MAC done
        SAVE_HIDDEN,    -- Latch hidden result, decide next step
        LOAD_OUTPUT,    -- Stream 16 hidden results to output MAC
        WAIT_OUTPUT,    -- Wait for output MAC done
        SAVE_OUTPUT,    -- Latch output result, decide next step
        ARGMAX,         -- Find max of 10 output logits
        DONE_STATE      -- Assert inference_done, return to IDLE
    );
    signal state : fsm_state_t := IDLE;

    -- -------------------------------------------------------------------------
    -- Storage Arrays
    -- -------------------------------------------------------------------------
    -- Input pixel buffer (784 × 16-bit Q8.8)
    type input_array_t is array (0 to INPUT_SIZE - 1) of fixed16_t;
    signal input_buffer : input_array_t := (others => (others => '0'));

    -- Hidden layer activation results (16 × 16-bit Q8.8)
    type hidden_array_t is array (0 to HIDDEN_SIZE - 1) of fixed16_t;
    signal hidden_results : hidden_array_t := (others => (others => '0'));

    -- Output layer logit results (10 × 32-bit signed, before ReLU)
    type output_array_t is array (0 to OUTPUT_SIZE - 1) of fixed16_t;
    signal output_results : output_array_t := (others => (others => '0'));

    -- -------------------------------------------------------------------------
    -- Counters
    -- -------------------------------------------------------------------------
    -- Which neuron is currently being computed (hidden: 0..15, output: 0..9)
    signal current_neuron : unsigned(3 downto 0) := (others => '0');

    -- Which pixel/input is currently being streamed (0..783 for hidden,
    -- 0..15 for output)
    signal pixel_counter  : unsigned(9 downto 0) := (others => '0');

    -- Argmax helper: index of current maximum neuron
    signal max_idx        : unsigned(3 downto 0) := (others => '0');
    signal max_val        : fixed16_t := (others => '0');
    signal argmax_counter : unsigned(3 downto 0) := (others => '0');

    -- -------------------------------------------------------------------------
    -- MAC Control Signals
    -- -------------------------------------------------------------------------
    signal mac_en      : std_logic := '0';
    signal mac_start   : std_logic := '0';
    signal mac_valid   : std_logic := '0';    -- valid_in to MAC
    signal mac_done    : std_logic;
    signal mac_vout    : std_logic;
    signal mac_data    : fixed16_t := (others => '0');
    signal mac_weight  : fixed16_t := (others => '0');
    signal mac_bias    : fixed16_t := (others => '0');
    signal mac_result  : fixed32_t;

    -- -------------------------------------------------------------------------
    -- ReLU Signals
    -- -------------------------------------------------------------------------
    signal relu_out    : fixed16_t;

    -- -------------------------------------------------------------------------
    -- ROM Control Signals
    -- -------------------------------------------------------------------------
    signal weight_addr   : unsigned(13 downto 0) := (others => '0');
    signal bias_addr     : unsigned(4 downto 0)  := (others => '0');
    signal weight_data   : fixed16_t;
    signal bias_data     : fixed16_t;

    -- -------------------------------------------------------------------------
    -- One-cycle delay for ROM (registered read latency = 1 cycle)
    -- -------------------------------------------------------------------------
    signal weight_valid_d : std_logic := '0';   -- delayed valid for ROM latency

    -- Track whether we are streaming to hidden or output MAC
    signal output_phase : std_logic := '0';   -- '0'=hidden, '1'=output

    -- Internal signal to latch current output result
    signal current_out_result : fixed16_t;

begin

    -- =========================================================================
    -- MAC Instantiation (shared between hidden and output layer processing)
    -- =========================================================================
    u_mac : mac
        port map (
            clk        => clk,
            rst_n      => rst_n,
            en         => mac_en,
            data_in    => mac_data,
            weight_in  => mac_weight,
            bias_in    => mac_bias,
            valid_in   => mac_valid,
            start      => mac_start,
            done       => mac_done,
            result_out => mac_result,
            valid_out  => mac_vout
        );

    -- =========================================================================
    -- ReLU Instantiation (used for hidden layer activations only)
    -- =========================================================================
    u_relu : relu
        port map (
            data_in  => mac_result,
            data_out => relu_out
        );

    -- =========================================================================
    -- Weight ROM Instantiation
    --   Address is computed by the FSM based on layer and neuron index.
    -- =========================================================================
    u_rom_weights : rom_weights
        generic map (
            ROM_FILE => "../../software/weights/weights_fixed.hex"
        )
        port map (
            clk      => clk,
            addr_in  => weight_addr,
            data_out => weight_data
        );

    -- =========================================================================
    -- Bias ROM Instantiation
    -- =========================================================================
    u_rom_biases : rom_biases
        port map (
            clk      => clk,
            addr_in  => bias_addr,
            data_out => bias_data
        );

    -- =========================================================================
    -- Output mux: select raw output result (no ReLU for output layer)
    -- =========================================================================
    current_out_result <= mac_result(15 downto 0)
                          when mac_result <= to_signed(INT16_MAX, 32)
                          else to_signed(INT16_MAX, 16);

    -- =========================================================================
    -- Main FSM Process
    -- =========================================================================
    fsm_proc : process(clk, rst_n)
        variable n      : integer;
        variable p      : integer;
        variable w_base : integer;
    begin
        if rst_n = '0' then
            -- Reset all registers
            state          <= IDLE;
            current_neuron <= (others => '0');
            pixel_counter  <= (others => '0');
            mac_en         <= '0';
            mac_start      <= '0';
            mac_valid      <= '0';
            mac_data       <= (others => '0');
            mac_weight     <= (others => '0');
            mac_bias       <= (others => '0');
            weight_addr    <= (others => '0');
            bias_addr      <= (others => '0');
            inference_done <= '0';
            predicted_class<= (others => '0');
            max_idx        <= (others => '0');
            max_val        <= (others => '0');
            argmax_counter <= (others => '0');
            output_phase   <= '0';
            hidden_results <= (others => (others => '0'));
            output_results <= (others => (others => '0'));
            weight_valid_d <= '0';

        elsif rising_edge(clk) then
            -- Default: clear one-cycle pulses
            mac_start      <= '0';
            inference_done <= '0';

            case state is

                -- ==============================================================
                -- IDLE: Wait for start_inference or pixel_stream_valid assertion.
                --   Transition: start_inference='1' or pixel_stream_valid='1' → BUFFER_INPUT
                -- ==============================================================
                when IDLE =>
                    mac_en         <= '0';
                    output_phase   <= '0';
                    current_neuron <= (others => '0');
                    pixel_counter  <= (others => '0');

                    if start_inference = '1' or pixel_stream_valid = '1' then
                        if pixel_stream_valid = '1' then
                            input_buffer(0) <= pixel_stream_in;
                            pixel_counter   <= to_unsigned(1, 10);
                        end if;
                        state <= BUFFER_INPUT;
                    end if;

                -- ==============================================================
                -- BUFFER_INPUT: Collect 784 input pixels into local RAM buffer.
                --   Once 784 pixels are stored, start computing hidden neurons.
                -- ==============================================================
                when BUFFER_INPUT =>
                    if pixel_stream_valid = '1' then
                        p := to_integer(pixel_counter);
                        input_buffer(p) <= pixel_stream_in;

                        if pixel_counter = to_unsigned(INPUT_SIZE - 1, 10) then
                            pixel_counter  <= (others => '0');
                            current_neuron <= (others => '0');
                            mac_start      <= '1';
                            mac_en         <= '1';
                            bias_addr      <= (others => '0');  -- bias[0]
                            weight_addr    <= (others => '0');  -- weight[0]
                            state          <= LOAD_HIDDEN;
                        else
                            pixel_counter <= pixel_counter + 1;
                        end if;
                    end if;

                -- ==============================================================
                -- LOAD_HIDDEN: Stream 784 input pixels from input_buffer to MAC
                --   for the current hidden neuron.
                -- ==============================================================
                when LOAD_HIDDEN =>
                    n := to_integer(current_neuron);
                    p := to_integer(pixel_counter);

                    -- Feed pixel from buffer and weight from ROM
                    mac_data   <= input_buffer(p);
                    mac_weight <= weight_data;   -- 1 cycle delayed from ROM
                    mac_valid  <= '1';

                    weight_addr   <= to_unsigned(n * 784 + p + 1, 14);
                    pixel_counter <= pixel_counter + 1;

                    -- After streaming all 784 pixels for this neuron:
                    if pixel_counter = to_unsigned(INPUT_SIZE - 1, 10) then
                        mac_en        <= '0';
                        mac_valid     <= '0';
                        pixel_counter <= (others => '0');
                        state         <= WAIT_HIDDEN;
                    end if;

                -- ==============================================================
                -- WAIT_HIDDEN: Wait for MAC done pulse.
                --   The MAC adds bias and asserts mac_done one cycle after en falls.
                --   Also latch bias data for this neuron (ROM latency).
                --   Transition: mac_done='1' → SAVE_HIDDEN
                -- ==============================================================
                when WAIT_HIDDEN =>
                    -- Ensure MAC data inputs are stable
                    mac_valid <= '0';

                    if mac_done = '1' then
                        state <= SAVE_HIDDEN;
                    end if;

                -- ==============================================================
                -- SAVE_HIDDEN: Capture result, advance neuron counter.
                --   - Apply ReLU to mac_result and store in hidden_results[n]
                --   - If more hidden neurons remain → prepare next neuron's MAC
                --   - Else → transition to output layer (LOAD_OUTPUT)
                -- ==============================================================
                when SAVE_HIDDEN =>
                    n := to_integer(current_neuron);

                    -- Latch ReLU-activated result for this neuron
                    hidden_results(n) <= relu_out;

                    if n = HIDDEN_SIZE - 1 then
                        -- All hidden neurons computed → switch to output layer
                        current_neuron <= (others => '0');
                        pixel_counter  <= (others => '0');
                        output_phase   <= '1';

                        -- Prepare first output neuron:
                        -- Bias ROM address: 16 + 0 = 16 (output biases start at 16)
                        bias_addr   <= to_unsigned(16, 5);
                        -- Weight ROM address: 16*784 + 0*16 + 0 = 12544
                        weight_addr <= to_unsigned(16 * 784, 14);
                        mac_start   <= '1';
                        mac_en      <= '1';
                        state       <= LOAD_OUTPUT;

                    else
                        -- Prepare next hidden neuron (n+1)
                        current_neuron <= current_neuron + 1;
                        -- Bias for neuron n+1
                        bias_addr   <= resize(current_neuron + 1, 5);
                        -- Weight base address for neuron n+1, input 0
                        weight_addr <= to_unsigned((n + 1) * 784, 14);
                        mac_start   <= '1';
                        mac_en      <= '1';
                        state       <= LOAD_HIDDEN;
                    end if;

                -- ==============================================================
                -- LOAD_OUTPUT: Stream 16 hidden activations to output MAC.
                --
                --   Each cycle: mac_data = hidden_results[pixel_counter]
                --   Weight address: 16*784 + current_neuron*16 + pixel_counter
                --   After 16 inputs, pull mac_en low.
                -- ==============================================================
                when LOAD_OUTPUT =>
                    n := to_integer(current_neuron);
                    p := to_integer(pixel_counter);

                    -- Drive hidden activation and weight
                    mac_data   <= hidden_results(p);
                    mac_weight <= weight_data;
                    mac_valid  <= '1';   -- We control flow here (no external valid)

                    -- Pre-address next weight
                    weight_addr   <= to_unsigned(16 * 784 + n * 16 + p + 1, 14);
                    pixel_counter <= pixel_counter + 1;

                    -- After 16 inputs (HIDDEN_SIZE):
                    if pixel_counter = to_unsigned(HIDDEN_SIZE - 1, 10) then
                        mac_en        <= '0';
                        mac_valid     <= '0';
                        pixel_counter <= (others => '0');
                        state         <= WAIT_OUTPUT;
                    end if;

                -- ==============================================================
                -- WAIT_OUTPUT: Wait for output neuron MAC to complete.
                --   Transition: mac_done='1' → SAVE_OUTPUT
                -- ==============================================================
                when WAIT_OUTPUT =>
                    mac_valid <= '0';

                    if mac_done = '1' then
                        state <= SAVE_OUTPUT;
                    end if;

                -- ==============================================================
                -- SAVE_OUTPUT: Store output logit (no ReLU for output layer).
                --   - Clip and store mac_result(15:0) into output_results[n]
                --   - If more output neurons remain → prepare next
                --   - Else → go to ARGMAX
                -- ==============================================================
                when SAVE_OUTPUT =>
                    n := to_integer(current_neuron);

                    -- Store clipped raw logit (no ReLU)
                    output_results(n) <= current_out_result;

                    if n = OUTPUT_SIZE - 1 then
                        -- All output neurons computed → find the maximum
                        -- Seed argmax with neuron 0
                        max_val        <= output_results(0);
                        max_idx        <= (others => '0');
                        argmax_counter <= to_unsigned(1, 4);  -- Start comparing from 1
                        state          <= ARGMAX;
                    else
                        -- Prepare next output neuron
                        current_neuron <= current_neuron + 1;
                        -- Bias: 16 + (n+1)
                        bias_addr   <= to_unsigned(16 + n + 1, 5);
                        -- Weight base: 16*784 + (n+1)*16
                        weight_addr <= to_unsigned(16 * 784 + (n + 1) * 16, 14);
                        mac_start   <= '1';
                        mac_en      <= '1';
                        state       <= LOAD_OUTPUT;
                    end if;

                -- ==============================================================
                -- ARGMAX: Iterate through output_results[0..9] and find max.
                --   Uses a simple linear scan: compare argmax_counter entry
                --   with current max_val, update if larger.
                --   After scanning all 10 entries → DONE_STATE.
                --
                --   NOTE: output_results are already fully latched by SAVE_OUTPUT.
                --   We scan entries 1..9 (entry 0 was seeded above).
                -- ==============================================================
                when ARGMAX =>
                    if argmax_counter < OUTPUT_SIZE then
                        -- Compare current candidate with running maximum
                        if output_results(to_integer(argmax_counter)) > max_val then
                            max_val <= output_results(to_integer(argmax_counter));
                            max_idx <= argmax_counter;
                        end if;
                        argmax_counter <= argmax_counter + 1;
                    else
                        -- All entries compared → record the winner
                        predicted_class <= max_idx;
                        state           <= DONE_STATE;
                    end if;

                -- ==============================================================
                -- DONE_STATE: Assert inference_done for one cycle, then idle.
                -- ==============================================================
                when DONE_STATE =>
                    inference_done <= '1';
                    state          <= IDLE;

            end case;

            -- =================================================================
            -- Bias latch: update mac_bias from ROM one cycle after bias_addr
            -- changes (ROM has 1-cycle registered latency).
            -- =================================================================
            mac_bias <= bias_data;

        end if;
    end process fsm_proc;

end architecture rtl;
