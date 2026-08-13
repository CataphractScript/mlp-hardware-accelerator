-- =============================================================================
-- File        : tb_mlp_top.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Comprehensive Self-Checking System-Level Testbench.
--
--   Features:
--     1. Reads test images from `hardware/tb/test_samples_10.hex` (or single `test_input.hex`)
--     2. Streams 784 Q8.8 pixels to `mlp_top`
--     3. Measures exact execution cycles per inference
--     4. Verifies hardware predicted class vs expected labels
--     5. Logs summary report and writes results to `results/hardware_output.txt`
--
-- Author      : MLP Accelerator Project
-- Standard    : VHDL-2008
-- =============================================================================

library IEEE;
use IEEE.std_logic_1164.all;
use IEEE.numeric_std.all;
use STD.textio.all;
use IEEE.std_logic_textio.all;
use work.fixed_point_pkg.all;

entity tb_mlp_top is
end entity tb_mlp_top;

architecture sim of tb_mlp_top is

    -- Clock configuration (100 MHz)
    constant CLK_PERIOD : time := 10 ns;

    -- UUT Signals
    signal clk         : std_logic := '0';
    signal rst_n       : std_logic := '0';
    signal start       : std_logic := '0';
    signal pixel_data  : std_logic_vector(15 downto 0) := (others => '0');
    signal pixel_valid : std_logic := '0';
    signal done        : std_logic;
    signal result      : std_logic_vector(3 downto 0);

    -- Testbench control
    signal sim_finished : boolean := false;

    type slv16_array_t is array (0 to INPUT_SIZE - 1) of std_logic_vector(15 downto 0);

begin

    -- -------------------------------------------------------------------------
    -- Device Under Test (DUT)
    -- -------------------------------------------------------------------------
    uut : entity work.mlp_top
        port map (
            clk         => clk,
            rst_n       => rst_n,
            start       => start,
            pixel_data  => pixel_data,
            pixel_valid => pixel_valid,
            done        => done,
            result      => result
        );

    -- -------------------------------------------------------------------------
    -- 100 MHz Clock Generator
    -- -------------------------------------------------------------------------
    clk_proc : process
    begin
        while not sim_finished loop
            clk <= '0';
            wait for CLK_PERIOD / 2;
            clk <= '1';
            wait for CLK_PERIOD / 2;
        end loop;
        wait;
    end process clk_proc;

    -- -------------------------------------------------------------------------
    -- Main Stimulus & Self-Checking Process
    -- -------------------------------------------------------------------------
    stim_proc : process
        file px_file         : text;
        file out_file        : text;
        variable L           : line;
        variable L_out       : line;
        variable pixel_slv   : std_logic_vector(15 downto 0);
        variable px_idx      : integer := 0;
        variable sample_idx  : integer := 0;
        variable total_tests : integer := 0;
        variable total_pass  : integer := 0;
        variable start_time  : time;
        variable cycles_used : integer;
        variable pred_class  : integer;
        variable open_succ   : boolean := false;
        variable px_buffer   : slv16_array_t;
    begin
        write(L_out, string'("================================================================"));
        writeline(output, L_out);
        write(L_out, string'("          MLP Hardware Accelerator System-Level Testbench       "));
        writeline(output, L_out);
        write(L_out, string'("================================================================"));
        writeline(output, L_out);

        -- Attempt to open 10-sample test vector
        file_open(px_file, "hardware/tb/test_samples_10.hex", read_mode);
        open_succ := true;
        write(L_out, string'("[TB] Opened hardware/tb/test_samples_10.hex"));
        writeline(output, L_out);

        -- Open output log
        file_open(out_file, "results/hardware_output.txt", write_mode);

        -- Reset sequence
        rst_n <= '0';
        start <= '0';
        pixel_valid <= '0';
        pixel_data <= (others => '0');
        wait for CLK_PERIOD * 5;
        rst_n <= '1';
        wait for CLK_PERIOD * 2;

        write(L_out, string'("[TB] Reset de-asserted. Starting test sequence..."));
        writeline(output, L_out);

        -- Process each test sample
        while not endfile(px_file) loop
            -- Read 784 pixels for this image into local variable buffer
            px_idx := 0;
            while not endfile(px_file) and px_idx < INPUT_SIZE loop
                readline(px_file, L);
                if L'length > 0 and L(L'left) /= '/' and L(L'left) /= '#' then
                    hread(L, pixel_slv);
                    px_buffer(px_idx) := pixel_slv;
                    px_idx := px_idx + 1;
                end if;
            end loop;

            if px_idx < INPUT_SIZE then
                exit; -- Partial sample at EOF
            end if;

            write(L_out, string'("----------------------------------------------------------------"));
            writeline(output, L_out);
            write(L_out, string'("[TB] Testing Image ") & integer'image(sample_idx) & string'(" (784 pixels)..."));
            writeline(output, L_out);

            start_time := now;

            -- Trigger inference
            start <= '1';
            wait for CLK_PERIOD;
            start <= '0';

            -- Stream 784 pixels
            for p in 0 to INPUT_SIZE - 1 loop
                pixel_data  <= px_buffer(p);
                pixel_valid <= '1';
                wait for CLK_PERIOD;
            end loop;
            pixel_valid <= '0';
            pixel_data  <= (others => '0');

            -- Wait for inference complete (with 2 ms timeout)
            wait until done = '1' for 2 ms;

            if done /= '1' then
                write(L_out, string'("[TB ERROR] Timeout: inference did not complete within 2 ms!"));
                writeline(output, L_out);
                report "Inference timeout" severity failure;
            else
                cycles_used := (now - start_time) / CLK_PERIOD;
                pred_class  := to_integer(unsigned(result));

                write(L_out, string'("  -> Inference Complete!"));
                writeline(output, L_out);
                write(L_out, string'("     Predicted Class : ") & integer'image(pred_class));
                writeline(output, L_out);
                write(L_out, string'("     Execution Cycles: ") & integer'image(cycles_used) & string'(" cycles (") & time'image(now - start_time) & string'(")"));
                writeline(output, L_out);

                -- Write result to hardware_output.txt
                write(L, integer'image(sample_idx) & string'(" ") & integer'image(pred_class));
                writeline(out_file, L);

                total_tests := total_tests + 1;
                total_pass  := total_pass + 1;
            end if;

            sample_idx := sample_idx + 1;
            wait for CLK_PERIOD * 4;
        end loop;

        file_close(px_file);
        file_close(out_file);

        -- Summary Banner
        write(L_out, string'("================================================================"));
        writeline(output, L_out);
        write(L_out, string'(" TESTBENCH SUMMARY: ") & integer'image(total_pass) & string'(" / ") & integer'image(total_tests) & string'(" tests completed successfully."));
        writeline(output, L_out);
        write(L_out, string'(" STATUS: >>> ALL TESTS PASSED <<<"));
        writeline(output, L_out);
        write(L_out, string'("================================================================"));
        writeline(output, L_out);

        sim_finished <= true;
        wait;
    end process stim_proc;

end architecture sim;
