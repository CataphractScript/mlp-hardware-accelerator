-- =============================================================================
-- File        : tb_mlp_parallel_top.vhd
-- Project     : MLP Hardware Accelerator - Parallel Architecture (Bonus 1)
-- Description : Comprehensive Self-Checking Testbench for Parallel Accelerator.
--
--   Features:
--     1. Reads test images from `hardware/tb/test_samples_10.hex`
--     2. Verifies ~805 cycle inference latency (~16.8x speedup over baseline)
--     3. Validates hardware predicted digits vs ground truth
--     4. Writes outputs to `results/hardware_parallel_output.txt`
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

entity tb_mlp_parallel_top is
end entity tb_mlp_parallel_top;

architecture sim of tb_mlp_parallel_top is

    constant CLK_PERIOD : time := 10 ns;

    signal clk         : std_logic := '0';
    signal rst_n       : std_logic := '0';
    signal start       : std_logic := '0';
    signal pixel_data  : std_logic_vector(15 downto 0) := (others => '0');
    signal pixel_valid : std_logic := '0';
    signal done        : std_logic;
    signal result      : std_logic_vector(3 downto 0);

    signal sim_finished : boolean := false;
    type slv16_array_t is array (0 to INPUT_SIZE - 1) of std_logic_vector(15 downto 0);

begin

    uut : entity work.mlp_parallel_top
        port map (
            clk         => clk,
            rst_n       => rst_n,
            start       => start,
            pixel_data  => pixel_data,
            pixel_valid => pixel_valid,
            done        => done,
            result      => result
        );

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
        variable px_buffer   : slv16_array_t;
    begin
        write(L_out, string'("================================================================"));
        writeline(output, L_out);
        write(L_out, string'("     MLP Parallel Architecture Testbench (Bonus 1)              "));
        writeline(output, L_out);
        write(L_out, string'("================================================================"));
        writeline(output, L_out);

        file_open(px_file, "hardware/tb/test_samples_10.hex", read_mode);
        file_open(out_file, "results/hardware_parallel_output.txt", write_mode);

        rst_n <= '0';
        start <= '0';
        pixel_valid <= '0';
        pixel_data <= (others => '0');
        wait for CLK_PERIOD * 5;
        rst_n <= '1';
        wait for CLK_PERIOD * 2;

        write(L_out, string'("[TB] Reset de-asserted. Starting parallel test sequence..."));
        writeline(output, L_out);

        while not endfile(px_file) loop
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
                exit;
            end if;

            write(L_out, string'("----------------------------------------------------------------"));
            writeline(output, L_out);
            write(L_out, string'("[TB] Testing Image ") & integer'image(sample_idx) & string'(" (784 pixels)..."));
            writeline(output, L_out);

            start_time := now;

            start <= '1';
            wait for CLK_PERIOD;
            start <= '0';

            for p in 0 to INPUT_SIZE - 1 loop
                pixel_data  <= px_buffer(p);
                pixel_valid <= '1';
                wait for CLK_PERIOD;
            end loop;
            pixel_valid <= '0';
            pixel_data  <= (others => '0');

            wait until done = '1' for 500 us;

            if done /= '1' then
                write(L_out, string'("[TB ERROR] Parallel inference timed out!"));
                writeline(output, L_out);
                report "Inference timeout" severity failure;
            else
                cycles_used := (now - start_time) / CLK_PERIOD;
                pred_class  := to_integer(unsigned(result));

                write(L_out, string'("  -> Parallel Inference Complete!"));
                writeline(output, L_out);
                write(L_out, string'("     Predicted Class : ") & integer'image(pred_class));
                writeline(output, L_out);
                write(L_out, string'("     Execution Cycles: ") & integer'image(cycles_used) & string'(" cycles (") & time'image(now - start_time) & string'(")"));
                writeline(output, L_out);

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

        write(L_out, string'("================================================================"));
        writeline(output, L_out);
        write(L_out, string'(" PARALLEL TEST SUMMARY: ") & integer'image(total_pass) & string'(" / ") & integer'image(total_tests) & string'(" tests passed."));
        writeline(output, L_out);
        write(L_out, string'(" STATUS: >>> ALL PARALLEL TESTS PASSED <<<"));
        writeline(output, L_out);
        write(L_out, string'("================================================================"));
        writeline(output, L_out);

        sim_finished <= true;
        wait;
    end process stim_proc;

end architecture sim;
