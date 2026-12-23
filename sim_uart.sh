#!/bin/bash
# Mo phong CNN + UART: testbench thu 3 byte tu uart_txd va so voi expected.txt.
set -e
cd "$(dirname "$0")"
python3 scripts/gen_wide_rom.py 5 >/dev/null
iverilog -g2005 -o sim_uart_out \
    tb/tb_top_uart.v rtl/top_uart.v rtl/uart_result_tx.v rtl/uart_tx.v \
    rtl/top.v rtl/controller.v rtl/dense_engine.v \
    rtl/mac.v rtl/relu.v \
    rtl/image_rom.v rtl/conv_weight_rom.v rtl/conv_bias_rom.v \
    rtl/dense_weight_rom.v rtl/dense_bias_rom.v \
    rtl/pool_ram.v
vvp sim_uart_out
