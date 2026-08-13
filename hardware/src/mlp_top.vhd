-- =============================================================================
-- File        : mlp_top.vhd
-- Project     : MLP Hardware Accelerator (784→16→10)
-- Description : Top-level entity for the MLP accelerator.
--
--   This is the boundary between the FPGA fabric and external logic (or an
--   AXI/GPIO interface). It simply instantiates the controller and provides
--   named wrappers for the external-facing ports.
--
--   Data Flow:
--     External agent asserts start='1' for one clock.
--     External agent streams 784 Q8.8 pixels on pixel_data, asserting
--     pixel_valid='1' each cycle a new pixel is available.
--     The controller sequences through all neurons and layers.
--     When inference is complete, done='1' for one cycle and result holds
--     the predicted digit class (0–9).
--
-- Port Description:
--   clk         : 100 MHz system clock (see timing.xdc)
--   rst_n       : Active-low asynchronous reset
--   start       : One-cycle pulse to begin inference
--   pixel_data  : Q8.8 signed input pixel (16-bit)
--   pixel_valid : High when pixel_data contains a valid pixel
--   done        : High for one clock when inference completes
--   result      : 4-bit predicted digit class (0–9)
--
-- Port Map Summary (controller ↔ mlp_top):
--   clk                → clk
--   rst_n              → rst_n
--   start_inference    → start
--   pixel_stream_in    → pixel_data
--   pixel_stream_valid → pixel_valid
--   inference_done     → done
--   predicted_class    → result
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
entity mlp_top is
    port (
        clk         : in  std_logic;                   -- 100 MHz clock
        rst_n       : in  std_logic;                   -- Active-low reset
        start       : in  std_logic;                   -- Begin inference
        pixel_data  : in  std_logic_vector(15 downto 0); -- Q8.8 pixel input
        pixel_valid : in  std_logic;                   -- Pixel handshake
        done        : out std_logic := '0';                   -- Inference complete
        result      : out std_logic_vector(3 downto 0) := (others => '0') -- Predicted class 0-9
    );
end entity mlp_top;

-- -----------------------------------------------------------------------------
-- Architecture
-- -----------------------------------------------------------------------------
architecture rtl of mlp_top is

    -- -------------------------------------------------------------------------
    -- Component Declaration
    -- -------------------------------------------------------------------------
    component controller is
        port (
            clk                : in  std_logic;
            rst_n              : in  std_logic;
            start_inference    : in  std_logic;
            pixel_stream_in    : in  fixed16_t;
            pixel_stream_valid : in  std_logic;
            inference_done     : out std_logic;
            predicted_class    : out unsigned(3 downto 0)
        );
    end component controller;

    -- -------------------------------------------------------------------------
    -- Internal Signals (type conversion intermediates)
    -- -------------------------------------------------------------------------
    signal pixel_signed : fixed16_t;
    signal class_uns    : unsigned(3 downto 0);

begin

    -- =========================================================================
    -- Type Conversions
    --   External ports use std_logic_vector for broad tool compatibility.
    --   Internally we use fixed16_t (signed) and unsigned for computations.
    -- =========================================================================

    -- Convert incoming pixel data from std_logic_vector to signed Q8.8
    pixel_signed <= signed(pixel_data);

    -- Convert internal unsigned class index to std_logic_vector output
    result <= std_logic_vector(class_uns);

    -- =========================================================================
    -- Controller Instantiation
    --
    --   Port Map:
    --     clk                ← clk               (system clock)
    --     rst_n              ← rst_n              (active-low reset)
    --     start_inference    ← start              (start pulse)
    --     pixel_stream_in    ← pixel_signed       (Q8.8 pixel)
    --     pixel_stream_valid ← pixel_valid        (valid handshake)
    --     inference_done     → done               (completion pulse)
    --     predicted_class    → class_uns          (winning class index)
    -- =========================================================================
    u_controller : controller
        port map (
            clk                => clk,
            rst_n              => rst_n,
            start_inference    => start,
            pixel_stream_in    => pixel_signed,
            pixel_stream_valid => pixel_valid,
            inference_done     => done,
            predicted_class    => class_uns
        );

end architecture rtl;
