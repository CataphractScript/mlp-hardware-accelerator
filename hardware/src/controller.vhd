-- =============================================================================
-- File        : controller.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Top-level inference controller FSM.
--
--   Orchestrates a complete forward pass through the MLP:
--     784 inputs → 16 hidden neurons (ReLU) → 10 output neurons → argmax
--
--   FSM States:
--     IDLE         : Waiting for start_inference / pixel input
--     BUFFER_INPUT : Buffering 784 input pixels
--     LOAD_HIDDEN  : Streaming 784 pixels to hidden MAC for current neuron
--     WAIT_HIDDEN  : Awaiting MAC completion
--     SAVE_HIDDEN  : Latching ReLU result, iterating hidden neurons
--     LOAD_OUTPUT  : Streaming 16 hidden activations to output MAC
--     WAIT_OUTPUT  : Awaiting output MAC completion
--     SAVE_OUTPUT  : Latching output logit, iterating output neurons
--     ARGMAX       : Finding class with maximum logit (0..9)
--     DONE_STATE   : Asserting inference_done completion pulse
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity controller is
    port (
        clk                : in  std_logic;
        rst_n              : in  std_logic;
        start_inference    : in  std_logic;
        pixel_stream_in    : in  fixed16_t;
        pixel_stream_valid : in  std_logic;
        inference_done     : out std_logic := '0';
        predicted_class    : out unsigned(3 downto 0) := (others => '0')
    );
end entity controller;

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
        IDLE,
        BUFFER_INPUT,
        LOAD_HIDDEN,
        WAIT_HIDDEN,
        SAVE_HIDDEN,
        LOAD_OUTPUT,
        WAIT_OUTPUT,
        SAVE_OUTPUT,
        ARGMAX,
        DONE_STATE
    );
    signal state : fsm_state_t := IDLE;

    -- -------------------------------------------------------------------------
    -- Internal Buffers
    -- -------------------------------------------------------------------------
    type input_array_t is array (0 to INPUT_SIZE - 1) of fixed16_t;
    signal input_buffer : input_array_t := (others => (others => '0'));

    type hidden_array_t is array (0 to HIDDEN_SIZE - 1) of fixed16_t;
    signal hidden_results : hidden_array_t := (others => (others => '0'));

    type output_array_t is array (0 to OUTPUT_SIZE - 1) of fixed16_t;
    signal output_results : output_array_t := (others => (others => '0'));

    -- -------------------------------------------------------------------------
    -- Counters
    -- -------------------------------------------------------------------------
    signal current_neuron : unsigned(3 downto 0) := (others => '0');
    signal pixel_counter  : unsigned(9 downto 0) := (others => '0');

    -- Argmax registers
    signal max_idx        : unsigned(3 downto 0) := (others => '0');
    signal max_val        : fixed16_t            := (others => '0');
    signal argmax_counter : unsigned(3 downto 0) := (others => '0');

    -- -------------------------------------------------------------------------
    -- MAC Signals
    -- -------------------------------------------------------------------------
    signal mac_en      : std_logic := '0';
    signal mac_start   : std_logic := '0';
    signal mac_valid   : std_logic := '0';
    signal mac_done    : std_logic;
    signal mac_vout    : std_logic;
    signal mac_data    : fixed16_t := (others => '0');
    signal mac_result  : fixed32_t := (others => '0');

    -- -------------------------------------------------------------------------
    -- ReLU Signals
    -- -------------------------------------------------------------------------
    signal relu_out    : fixed16_t;

    -- -------------------------------------------------------------------------
    -- ROM Signals
    -- -------------------------------------------------------------------------
    signal weight_addr : unsigned(13 downto 0) := (others => '0');
    signal bias_addr   : unsigned(4 downto 0)  := (others => '0');
    signal weight_data : fixed16_t             := (others => '0');
    signal bias_data   : fixed16_t             := (others => '0');

begin

    -- =========================================================================
    -- Module Instantiations
    -- =========================================================================
    u_mac : mac
        port map (
            clk        => clk,
            rst_n      => rst_n,
            en         => mac_en,
            data_in    => mac_data,
            weight_in  => weight_data,
            bias_in    => bias_data,
            valid_in   => mac_valid,
            start      => mac_start,
            done       => mac_done,
            result_out => mac_result,
            valid_out  => mac_vout
        );

    u_relu : relu
        port map (
            data_in  => mac_result,
            data_out => relu_out
        );

    u_rom_weights : rom_weights
        generic map (
            ROM_FILE => "../../software/weights/weights_fixed.hex"
        )
        port map (
            clk      => clk,
            addr_in  => weight_addr,
            data_out => weight_data
        );

    u_rom_biases : rom_biases
        port map (
            clk      => clk,
            addr_in  => bias_addr,
            data_out => bias_data
        );

    -- =========================================================================
    -- Main Controller FSM Process
    -- =========================================================================
    fsm_proc : process(clk, rst_n)
        variable n : integer;
        variable p : integer;
    begin
        if rst_n = '0' then
            state           <= IDLE;
            current_neuron  <= (others => '0');
            pixel_counter   <= (others => '0');
            mac_en          <= '0';
            mac_start       <= '0';
            mac_valid       <= '0';
            mac_data        <= (others => '0');
            weight_addr     <= (others => '0');
            bias_addr       <= (others => '0');
            inference_done  <= '0';
            predicted_class <= (others => '0');
            max_idx         <= (others => '0');
            max_val         <= (others => '0');
            argmax_counter  <= (others => '0');
            hidden_results  <= (others => (others => '0'));
            output_results  <= (others => (others => '0'));

        elsif rising_edge(clk) then
            -- Default pulse resets
            mac_start      <= '0';
            inference_done <= '0';

            case state is

                -- -------------------------------------------------------------
                -- IDLE: Await inference trigger
                -- -------------------------------------------------------------
                when IDLE =>
                    mac_en         <= '0';
                    mac_valid      <= '0';
                    current_neuron <= (others => '0');
                    pixel_counter  <= (others => '0');

                    if start_inference = '1' or pixel_stream_valid = '1' then
                        if pixel_stream_valid = '1' then
                            input_buffer(0) <= pixel_stream_in;
                            pixel_counter   <= to_unsigned(1, 10);
                        end if;
                        state <= BUFFER_INPUT;
                    end if;

                -- -------------------------------------------------------------
                -- BUFFER_INPUT: Read 784 input pixels into local memory
                -- -------------------------------------------------------------
                when BUFFER_INPUT =>
                    if pixel_stream_valid = '1' then
                        p := to_integer(pixel_counter);
                        input_buffer(p) <= pixel_stream_in;

                        if pixel_counter = to_unsigned(INPUT_SIZE - 2, 10) then
                            -- At p = 782, pre-set address 0 for ROM read pipeline
                            weight_addr <= to_unsigned(0, 14);
                            bias_addr   <= to_unsigned(0, 5);
                            pixel_counter <= pixel_counter + 1;
                        elsif pixel_counter = to_unsigned(INPUT_SIZE - 1, 10) then
                            -- At p = 783, address 0 is ready; schedule address 1 for next clock
                            pixel_counter  <= (others => '0');
                            current_neuron <= (others => '0');
                            mac_start      <= '1';
                            mac_en         <= '1';
                            mac_valid      <= '1';
                            mac_data       <= input_buffer(0);
                            weight_addr    <= to_unsigned(1, 14);
                            state          <= LOAD_HIDDEN;
                        else
                            weight_addr <= to_unsigned(0, 14);
                            bias_addr   <= to_unsigned(0, 5);
                            pixel_counter <= pixel_counter + 1;
                        end if;
                    end if;

                -- -------------------------------------------------------------
                -- LOAD_HIDDEN: Stream 784 pixels to MAC for current hidden neuron
                -- -------------------------------------------------------------
                when LOAD_HIDDEN =>
                    n := to_integer(current_neuron);
                    p := to_integer(pixel_counter);

                    if p < INPUT_SIZE - 1 then
                        mac_data      <= input_buffer(p + 1);
                        weight_addr   <= to_unsigned(n * 784 + p + 2, 14);
                        pixel_counter <= pixel_counter + 1;
                        mac_valid     <= '1';
                        mac_en        <= '1';
                    else
                        mac_en        <= '0';
                        mac_valid     <= '0';
                        pixel_counter <= (others => '0');
                        weight_addr   <= to_unsigned((n + 1) * 784, 14);
                        state         <= WAIT_HIDDEN;
                    end if;

                -- -------------------------------------------------------------
                -- WAIT_HIDDEN: Await MAC completion
                -- -------------------------------------------------------------
                when WAIT_HIDDEN =>
                    mac_en    <= '0';
                    mac_valid <= '0';
                    if mac_done = '1' then
                        state <= SAVE_HIDDEN;
                    end if;

                -- -------------------------------------------------------------
                -- SAVE_HIDDEN: Latch ReLU output and step to next neuron
                -- -------------------------------------------------------------
                when SAVE_HIDDEN =>
                    n := to_integer(current_neuron);
                    hidden_results(n) <= relu_out;

                    if n = HIDDEN_SIZE - 1 then
                        -- All 16 hidden neurons complete -> Prepare Output Layer
                        current_neuron <= (others => '0');
                        pixel_counter  <= (others => '0');
                        mac_start      <= '1';
                        mac_en         <= '1';
                        mac_valid      <= '1';
                        mac_data       <= hidden_results(0);
                        bias_addr      <= to_unsigned(16, 5);               -- Output bias 0
                        weight_addr    <= to_unsigned(16 * 784 + 1, 14);    -- Pre-set address 1
                        state          <= LOAD_OUTPUT;
                    else
                        -- Advance to next hidden neuron (n + 1)
                        current_neuron <= current_neuron + 1;
                        pixel_counter  <= (others => '0');
                        mac_start      <= '1';
                        mac_en         <= '1';
                        mac_valid      <= '1';
                        mac_data       <= input_buffer(0);
                        bias_addr      <= to_unsigned(n + 1, 5);
                        weight_addr    <= to_unsigned((n + 1) * 784 + 1, 14); -- Pre-set address 1
                        state          <= LOAD_HIDDEN;
                    end if;

                -- -------------------------------------------------------------
                -- LOAD_OUTPUT: Stream 16 hidden activations to output MAC
                -- -------------------------------------------------------------
                when LOAD_OUTPUT =>
                    n := to_integer(current_neuron);
                    p := to_integer(pixel_counter);

                    if p < HIDDEN_SIZE - 1 then
                        mac_data      <= hidden_results(p + 1);
                        weight_addr   <= to_unsigned(16 * 784 + n * 16 + p + 2, 14);
                        pixel_counter <= pixel_counter + 1;
                        mac_valid     <= '1';
                        mac_en        <= '1';
                    else
                        mac_en        <= '0';
                        mac_valid     <= '0';
                        pixel_counter <= (others => '0');
                        weight_addr   <= to_unsigned(16 * 784 + (n + 1) * 16, 14);
                        state         <= WAIT_OUTPUT;
                    end if;

                -- -------------------------------------------------------------
                -- WAIT_OUTPUT: Await output MAC completion
                -- -------------------------------------------------------------
                when WAIT_OUTPUT =>
                    mac_en    <= '0';
                    mac_valid <= '0';
                    if mac_done = '1' then
                        state <= SAVE_OUTPUT;
                    end if;

                -- -------------------------------------------------------------
                -- SAVE_OUTPUT: Latch saturated raw output logit (no ReLU)
                -- -------------------------------------------------------------
                when SAVE_OUTPUT =>
                    n := to_integer(current_neuron);
                    output_results(n) <= fp_saturate16(mac_result);

                    if n = OUTPUT_SIZE - 1 then
                        -- All 10 output neurons complete -> Start Argmax scan
                        max_val        <= output_results(0);
                        max_idx        <= (others => '0');
                        argmax_counter <= to_unsigned(1, 4);
                        state          <= ARGMAX;
                    else
                        -- Advance to next output neuron (n + 1)
                        current_neuron <= current_neuron + 1;
                        pixel_counter  <= (others => '0');
                        mac_start      <= '1';
                        mac_en         <= '1';
                        mac_valid      <= '1';
                        mac_data       <= hidden_results(0);
                        bias_addr      <= to_unsigned(16 + n + 1, 5);
                        weight_addr    <= to_unsigned(16 * 784 + (n + 1) * 16 + 1, 14);
                        state          <= LOAD_OUTPUT;
                    end if;

                -- -------------------------------------------------------------
                -- ARGMAX: Scan output logits and select maximum class index
                -- -------------------------------------------------------------
                when ARGMAX =>
                    if argmax_counter < OUTPUT_SIZE then
                        if output_results(to_integer(argmax_counter)) > max_val then
                            max_val <= output_results(to_integer(argmax_counter));
                            max_idx <= argmax_counter;
                        end if;
                        argmax_counter <= argmax_counter + 1;
                    else
                        predicted_class <= max_idx;
                        state           <= DONE_STATE;
                    end if;

                -- -------------------------------------------------------------
                -- DONE_STATE: Pulse inference_done and return to IDLE
                -- -------------------------------------------------------------
                when DONE_STATE =>
                    inference_done <= '1';
                    state          <= IDLE;

            end case;
        end if;
    end process fsm_proc;

end architecture rtl;
