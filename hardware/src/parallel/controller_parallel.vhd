-- =============================================================================
-- File        : controller_parallel.vhd
-- Project     : MLP Hardware Accelerator - Parallel Architecture (Bonus 1)
-- Description : High-Throughput Parallel Inference Controller FSM.
--
--   Orchestrates concurrent inference across 16 parallel MAC lanes:
--     1. BUFFER_INPUT: Read 784 pixels
--     2. STREAM_HIDDEN: Stream 784 pixels to 16 parallel MACs (784 cycles)
--     3. WAIT_HIDDEN: Parallel bias addition + ReLU (2 cycles)
--     4. STREAM_OUTPUT: Stream 16 hidden outputs to 10 parallel MACs (16 cycles)
--     5. WAIT_OUTPUT: Parallel bias addition (2 cycles)
--     6. ARGMAX: Find maximum class
--     7. DONE_STATE: Pulse inference_done
--
--   Total Inference Latency: ~805 cycles (~16.8x faster than baseline)
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

entity controller_parallel is
    port (
        clk                : in  std_logic;
        rst_n              : in  std_logic;
        start_inference    : in  std_logic;
        pixel_stream_in    : in  fixed16_t;
        pixel_stream_valid : in  std_logic;
        inference_done     : out std_logic := '0';
        predicted_class    : out unsigned(3 downto 0) := (others => '0')
    );
end entity controller_parallel;

architecture rtl of controller_parallel is

    -- -------------------------------------------------------------------------
    -- Components
    -- -------------------------------------------------------------------------
    component mac_parallel is
        port (
            clk             : in  std_logic;
            rst_n           : in  std_logic;
            en              : in  std_logic;
            start           : in  std_logic;
            valid_in        : in  std_logic;
            data_in         : in  fixed16_t;
            hidden_weights  : in  fixed16_array_hidden_t;
            output_weights  : in  fixed16_array_output_t;
            hidden_biases   : in  fixed16_array_hidden_t;
            output_biases   : in  fixed16_array_output_t;
            is_output_layer : in  std_logic;
            done            : out std_logic;
            hidden_results  : out fixed16_array_hidden_t;
            output_results  : out fixed16_array_output_t
        );
    end component mac_parallel;

    component rom_weights_parallel is
        port (
            clk            : in  std_logic;
            hidden_addr_in : in  unsigned(9 downto 0);
            hidden_weights : out fixed16_array_hidden_t;
            output_addr_in : in  unsigned(3 downto 0);
            output_weights : out fixed16_array_output_t
        );
    end component rom_weights_parallel;

    component rom_biases_parallel is
        port (
            hidden_biases : out fixed16_array_hidden_t;
            output_biases : out fixed16_array_output_t
        );
    end component rom_biases_parallel;

    -- -------------------------------------------------------------------------
    -- FSM State
    -- -------------------------------------------------------------------------
    type state_t is (
        IDLE,
        BUFFER_INPUT,
        STREAM_HIDDEN,
        WAIT_HIDDEN,
        STREAM_OUTPUT,
        WAIT_OUTPUT,
        ARGMAX,
        DONE_STATE
    );
    signal state : state_t := IDLE;

    -- -------------------------------------------------------------------------
    -- Buffers & Counters
    -- -------------------------------------------------------------------------
    type input_array_t is array (0 to INPUT_SIZE - 1) of fixed16_t;
    signal input_buffer : input_array_t := (others => (others => '0'));

    signal pixel_counter : unsigned(9 downto 0) := (others => '0');

    -- Parallel MAC controls
    signal mac_en          : std_logic := '0';
    signal mac_start       : std_logic := '0';
    signal mac_valid       : std_logic := '0';
    signal mac_data        : fixed16_t := (others => '0');
    signal is_output_layer : std_logic := '0';
    signal mac_done        : std_logic;

    -- Parallel ROM signals
    signal hidden_addr    : unsigned(9 downto 0) := (others => '0');
    signal output_addr    : unsigned(3 downto 0) := (others => '0');
    signal hidden_weights : fixed16_array_hidden_t := (others => (others => '0'));
    signal output_weights : fixed16_array_output_t := (others => (others => '0'));
    signal hidden_biases  : fixed16_array_hidden_t := (others => (others => '0'));
    signal output_biases  : fixed16_array_output_t := (others => (others => '0'));

    -- Latched results
    signal hidden_results_mac : fixed16_array_hidden_t;
    signal output_results_mac : fixed16_array_output_t;
    signal hidden_results_reg : fixed16_array_hidden_t := (others => (others => '0'));
    signal output_results_reg : fixed16_array_output_t := (others => (others => '0'));

    -- Argmax scan
    signal max_idx        : unsigned(3 downto 0) := (others => '0');
    signal max_val        : fixed16_t            := (others => '0');
    signal argmax_counter : unsigned(3 downto 0) := (others => '0');

begin

    -- =========================================================================
    -- Instantiations
    -- =========================================================================
    u_mac_par : mac_parallel
        port map (
            clk             => clk,
            rst_n           => rst_n,
            en              => mac_en,
            start           => mac_start,
            valid_in        => mac_valid,
            data_in         => mac_data,
            hidden_weights  => hidden_weights,
            output_weights  => output_weights,
            hidden_biases   => hidden_biases,
            output_biases   => output_biases,
            is_output_layer => is_output_layer,
            done            => mac_done,
            hidden_results  => hidden_results_mac,
            output_results  => output_results_mac
        );

    u_rom_w_par : rom_weights_parallel
        port map (
            clk            => clk,
            hidden_addr_in => hidden_addr,
            hidden_weights => hidden_weights,
            output_addr_in => output_addr,
            output_weights => output_weights
        );

    u_rom_b_par : rom_biases_parallel
        port map (
            hidden_biases => hidden_biases,
            output_biases => output_biases
        );

    -- =========================================================================
    -- Controller FSM Process
    -- =========================================================================
    fsm_proc : process(clk, rst_n)
        variable p : integer;
    begin
        if rst_n = '0' then
            state              <= IDLE;
            pixel_counter      <= (others => '0');
            mac_en             <= '0';
            mac_start          <= '0';
            mac_valid          <= '0';
            mac_data           <= (others => '0');
            is_output_layer    <= '0';
            hidden_addr        <= (others => '0');
            output_addr        <= (others => '0');
            inference_done     <= '0';
            predicted_class    <= (others => '0');
            max_idx            <= (others => '0');
            max_val            <= (others => '0');
            argmax_counter     <= (others => '0');
            hidden_results_reg <= (others => (others => '0'));
            output_results_reg <= (others => (others => '0'));

        elsif rising_edge(clk) then
            mac_start      <= '0';
            inference_done <= '0';

            case state is

                -- -------------------------------------------------------------
                -- IDLE
                -- -------------------------------------------------------------
                when IDLE =>
                    mac_en          <= '0';
                    mac_valid       <= '0';
                    pixel_counter   <= (others => '0');
                    is_output_layer <= '0';

                    if start_inference = '1' or pixel_stream_valid = '1' then
                        if pixel_stream_valid = '1' then
                            input_buffer(0) <= pixel_stream_in;
                            pixel_counter   <= to_unsigned(1, 10);
                        end if;
                        state <= BUFFER_INPUT;
                    end if;

                -- -------------------------------------------------------------
                -- BUFFER_INPUT: Read 784 pixels
                -- -------------------------------------------------------------
                when BUFFER_INPUT =>
                    if pixel_stream_valid = '1' then
                        p := to_integer(pixel_counter);
                        input_buffer(p) <= pixel_stream_in;

                        if pixel_counter = to_unsigned(INPUT_SIZE - 2, 10) then
                            hidden_addr   <= to_unsigned(0, 10);
                            pixel_counter <= pixel_counter + 1;
                        elsif pixel_counter = to_unsigned(INPUT_SIZE - 1, 10) then
                            pixel_counter   <= (others => '0');
                            mac_start       <= '1';
                            mac_en          <= '1';
                            mac_valid       <= '1';
                            mac_data        <= input_buffer(0);
                            hidden_addr     <= to_unsigned(1, 10);
                            is_output_layer <= '0';
                            state           <= STREAM_HIDDEN;
                        else
                            hidden_addr   <= to_unsigned(0, 10);
                            pixel_counter <= pixel_counter + 1;
                        end if;
                    end if;

                -- -------------------------------------------------------------
                -- STREAM_HIDDEN: Broadcast each pixel to 16 MACs concurrently
                -- -------------------------------------------------------------
                when STREAM_HIDDEN =>
                    p := to_integer(pixel_counter);

                    if p < INPUT_SIZE - 1 then
                        mac_data      <= input_buffer(p + 1);
                        hidden_addr   <= to_unsigned(p + 2, 10);
                        pixel_counter <= pixel_counter + 1;
                        mac_valid     <= '1';
                        mac_en        <= '1';
                    else
                        mac_en        <= '0';
                        mac_valid     <= '0';
                        pixel_counter <= (others => '0');
                        output_addr   <= to_unsigned(0, 4); -- Pre-set output ROM address 0
                        state         <= WAIT_HIDDEN;
                    end if;

                -- -------------------------------------------------------------
                -- WAIT_HIDDEN: Await parallel MAC completion
                -- -------------------------------------------------------------
                when WAIT_HIDDEN =>
                    mac_en    <= '0';
                    mac_valid <= '0';

                    if mac_done = '1' then
                        hidden_results_reg <= hidden_results_mac;
                        -- Trigger output layer parallel MAC
                        pixel_counter   <= (others => '0');
                        mac_start       <= '1';
                        mac_en          <= '1';
                        mac_valid       <= '1';
                        mac_data        <= hidden_results_mac(0);
                        output_addr     <= to_unsigned(1, 4);
                        is_output_layer <= '1';
                        state           <= STREAM_OUTPUT;
                    end if;

                -- -------------------------------------------------------------
                -- STREAM_OUTPUT: Broadcast 16 hidden activations to 10 MACs
                -- -------------------------------------------------------------
                when STREAM_OUTPUT =>
                    p := to_integer(pixel_counter);

                    if p < HIDDEN_SIZE - 1 then
                        mac_data      <= hidden_results_reg(p + 1);
                        if p < HIDDEN_SIZE - 2 then
                            output_addr <= to_unsigned(p + 2, 4);
                        else
                            output_addr <= (others => '0');
                        end if;
                        pixel_counter <= pixel_counter + 1;
                        mac_valid     <= '1';
                        mac_en        <= '1';
                    else
                        mac_en        <= '0';
                        mac_valid     <= '0';
                        pixel_counter <= (others => '0');
                        state         <= WAIT_OUTPUT;
                    end if;

                -- -------------------------------------------------------------
                -- WAIT_OUTPUT: Await output MAC completion
                -- -------------------------------------------------------------
                when WAIT_OUTPUT =>
                    mac_en    <= '0';
                    mac_valid <= '0';

                    if mac_done = '1' then
                        output_results_reg <= output_results_mac;
                        max_val            <= output_results_mac(0);
                        max_idx            <= (others => '0');
                        argmax_counter     <= to_unsigned(1, 4);
                        state              <= ARGMAX;
                    end if;

                -- -------------------------------------------------------------
                -- ARGMAX: Scan 10 logits and find maximum class
                -- -------------------------------------------------------------
                when ARGMAX =>
                    if argmax_counter < OUTPUT_SIZE then
                        if output_results_reg(to_integer(argmax_counter)) > max_val then
                            max_val <= output_results_reg(to_integer(argmax_counter));
                            max_idx <= argmax_counter;
                        end if;
                        argmax_counter <= argmax_counter + 1;
                    else
                        predicted_class <= max_idx;
                        state           <= DONE_STATE;
                    end if;

                -- -------------------------------------------------------------
                -- DONE_STATE: Pulse inference_done
                -- -------------------------------------------------------------
                when DONE_STATE =>
                    inference_done <= '1';
                    state          <= IDLE;

            end case;
        end if;
    end process fsm_proc;

end architecture rtl;
