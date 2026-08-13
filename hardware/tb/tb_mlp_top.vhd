-- =============================================================================
-- File        : tb_mlp_top.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : System-level testbench for the MLP top-level entity.
--
--   Procedure:
--     1. Apply reset for 2 clock cycles.
--     2. Optionally read test input from a file (TEXTIO example included).
--        If the file is not found, falls back to streaming all-zero pixels
--        (black MNIST image → typically predicts class 0 or a low-confidence
--        class with placeholder weights).
--     3. Assert start='1' for one cycle.
--     4. Stream 784 Q8.8 pixel values via pixel_data / pixel_valid.
--     5. Wait for the 'done' signal to be asserted.
--     6. Report the predicted_class value.
--
--   TEXTIO File Format (software/test/test_input.hex):
--     One hex value per line, representing a signed 16-bit Q8.8 pixel.
--     Example line: "0100" means +1.0 in Q8.8 (256 decimal).
--     784 lines expected (one per MNIST pixel after quantization).
--     Generate with: python3 software/scripts/quantize.py --dump-test
--
--   Simulation Parameters:
--     CLK_PERIOD : 10 ns (100 MHz)
--     TIMEOUT    : 5,000,000 ns (5 ms) — long enough for full inference
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use work.fixed_point_pkg.all;

-- TEXTIO for file reading and console output
use STD.textio.all;
use IEEE.std_logic_textio.all;

entity tb_mlp_top is
end entity tb_mlp_top;

architecture sim of tb_mlp_top is

    -- -------------------------------------------------------------------------
    -- DUT Component
    -- -------------------------------------------------------------------------
    component mlp_top is
        port (
            clk         : in  std_logic;
            rst_n       : in  std_logic;
            start       : in  std_logic;
            pixel_data  : in  std_logic_vector(15 downto 0);
            pixel_valid : in  std_logic;
            done        : out std_logic;
            result      : out std_logic_vector(3 downto 0)
        );
    end component mlp_top;

    -- -------------------------------------------------------------------------
    -- Timing Parameters
    -- -------------------------------------------------------------------------
    constant CLK_PERIOD : time := 10 ns;     -- 100 MHz
    constant TIMEOUT    : time := 5_000_000 ns;  -- 5 ms simulation timeout

    -- -------------------------------------------------------------------------
    -- DUT Signals
    -- -------------------------------------------------------------------------
    signal clk         : std_logic := '0';
    signal rst_n       : std_logic := '0';
    signal start       : std_logic := '0';
    signal pixel_data  : std_logic_vector(15 downto 0) := (others => '0');
    signal pixel_valid : std_logic := '0';
    signal done        : std_logic;
    signal result      : std_logic_vector(3 downto 0);

    -- -------------------------------------------------------------------------
    -- Testbench Control
    -- -------------------------------------------------------------------------
    signal sim_done   : boolean := false;

    -- -------------------------------------------------------------------------
    -- Pixel Buffer (784 Q8.8 values loaded from file or defaulted to zero)
    -- -------------------------------------------------------------------------
    type pixel_array_t is array (0 to INPUT_SIZE - 1) of std_logic_vector(15 downto 0);
    signal pixel_buffer : pixel_array_t := (others => (others => '0'));
    signal pixels_loaded : boolean := false;

begin

    -- =========================================================================
    -- Clock Generation: 100 MHz, halts when sim_done
    -- =========================================================================
    clk <= not clk after CLK_PERIOD / 2 when not sim_done else '0';

    -- =========================================================================
    -- DUT Instantiation
    -- =========================================================================
    dut : mlp_top
        port map (
            clk         => clk,
            rst_n       => rst_n,
            start       => start,
            pixel_data  => pixel_data,
            pixel_valid => pixel_valid,
            done        => done,
            result      => result
        );

    -- =========================================================================
    -- Pixel File Load Process
    --   Reads 784 hex values from software/test/test_input.hex.
    --   Each line: 4 hex nibbles = 16-bit signed Q8.8 pixel.
    --   If the file cannot be opened, all-zero pixels are used instead.
    --
    --   This process runs once at the start of simulation (time 0).
    --   The loaded data is stored in pixel_buffer for the stimulus process.
    --
    --   To use $readmemh instead (ModelSim / Questa / Vivado XSIM):
    --     Uncomment the $readmemh line below and remove the TEXTIO section.
    --     The mixed-language note is left as documentation.
    -- =========================================================================
    -- Note on $readmemh:
    --   In VHDL-2008 you CANNOT directly call $readmemh (that is a Verilog
    --   system task). Use TEXTIO as shown below. Vivado XSIM supports a
    --   VHDL wrapper if you link a Verilog module, but pure VHDL simulation
    --   relies on TEXTIO for file I/O.

    load_proc : process
        file     pixel_file  : text;
        variable file_status : file_open_status;
        variable L           : line;
        variable pixel_slv   : std_logic_vector(15 downto 0);
        variable idx         : integer := 0;
        variable L_out       : line;
    begin
        -- Attempt to open test input file
        file_open(file_status, pixel_file,
                  "../../software/test/test_input.hex",
                  read_mode);

        if file_status = open_ok then
            -- File found: read 784 hex-encoded pixel values
            write(L_out, string'("[TB] Loading pixels from test_input.hex..."));
            writeline(output, L_out);

            while not endfile(pixel_file) and idx < INPUT_SIZE loop
                readline(pixel_file, L);
                hread(L, pixel_slv);   -- Read 4 hex chars as std_logic_vector(15:0)
                pixel_buffer(idx) <= pixel_slv;
                idx := idx + 1;
            end loop;
            file_close(pixel_file);

            write(L_out, string'("[TB] Loaded "));
            write(L_out, idx);
            write(L_out, string'(" pixels from file."));
            writeline(output, L_out);
        else
            -- File not found: use all-zero pixels (black image)
            write(L_out, string'("[TB] test_input.hex not found. Using all-zero pixels (black image)."));
            writeline(output, L_out);
            -- pixel_buffer is already initialized to all zeros
        end if;

        pixels_loaded <= true;
        wait;
    end process load_proc;

    -- =========================================================================
    -- Stimulus Process
    -- =========================================================================
    stim_proc : process
        file     out_f  : text;
        variable f_stat : file_open_status;
        variable L      : line;
    begin
        -- ------------------------------------------------------------------
        -- Wait for pixel buffer to be loaded
        -- ------------------------------------------------------------------
        wait until pixels_loaded = true;
        wait for CLK_PERIOD;

        -- ------------------------------------------------------------------
        -- Phase 1: Apply reset for 2 clock cycles (active-low)
        -- ------------------------------------------------------------------
        write(L, string'("[TB] Applying reset..."));
        writeline(output, L);

        rst_n <= '0';
        wait for 2 * CLK_PERIOD;
        rst_n <= '1';

        write(L, string'("[TB] Reset released."));
        writeline(output, L);

        -- Wait one cycle after reset release for internals to stabilize
        wait for CLK_PERIOD;

        -- ------------------------------------------------------------------
        -- Phase 2: Assert start for one cycle
        -- ------------------------------------------------------------------
        write(L, string'("[TB] Asserting start..."));
        writeline(output, L);

        start <= '1';
        wait for CLK_PERIOD;
        start <= '0';

        -- ------------------------------------------------------------------
        -- Phase 3: Stream 784 pixel values (one per clock, pixel_valid='1')
        --   The controller processes them as they arrive.
        -- ------------------------------------------------------------------
        write(L, string'("[TB] Streaming 784 pixels..."));
        writeline(output, L);

        for i in 0 to INPUT_SIZE - 1 loop
            pixel_data  <= pixel_buffer(i);
            pixel_valid <= '1';
            wait for CLK_PERIOD;
        end loop;

        -- De-assert valid after last pixel
        pixel_valid <= '0';
        pixel_data  <= (others => '0');

        write(L, string'("[TB] Pixel stream complete. Waiting for done..."));
        writeline(output, L);

        -- ------------------------------------------------------------------
        -- Phase 4: Wait for done signal with timeout
        -- ------------------------------------------------------------------
        wait until done = '1' for TIMEOUT;

        -- ------------------------------------------------------------------
        -- Phase 5: Report result
        -- ------------------------------------------------------------------
        write(L, string'(""));
        writeline(output, L);
        write(L, string'("=== MLP Inference Complete ==="));
        writeline(output, L);

        if done = '1' then
            write(L, string'("  Predicted class  : "));
            write(L, to_integer(unsigned(result)));
            writeline(output, L);

            write(L, string'("  Result bits (bin): "));
            write(L, result);
            writeline(output, L);

            write(L, string'("  Status: INFERENCE SUCCESSFUL"));
            writeline(output, L);

            -- Write hardware result to results/hardware_output.txt for software evaluation
            file_open(f_stat, out_f, "../results/hardware_output.txt", write_mode);
            if f_stat = open_ok then
                write(L, 0);   -- Image index 0
                write(L, string'(" "));
                write(L, to_integer(unsigned(result)));
                writeline(out_f, L);
                file_close(out_f);
            end if;
        else
            write(L, string'("  *** TIMEOUT: done signal never asserted within "));
            write(L, TIMEOUT);
            write(L, string'(" ***"));
            writeline(output, L);
            write(L, string'("  Status: FAIL (TIMEOUT)"));
            writeline(output, L);
        end if;
        write(L, string'("=============================="));
        writeline(output, L);

        -- ------------------------------------------------------------------
        -- End simulation
        -- ------------------------------------------------------------------
        wait for 10 * CLK_PERIOD;
        sim_done <= true;
        wait;
    end process stim_proc;

    -- =========================================================================
    -- Timeout Watchdog: if done never arrives, force termination
    -- =========================================================================
    watchdog : process
    begin
        wait for TIMEOUT + 100 ns;
        if done /= '1' then
            report "[TB] WATCHDOG: Simulation timeout! done never asserted." severity failure;
        end if;
        wait;
    end process watchdog;

end architecture sim;
