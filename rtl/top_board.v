// ============================================================================
// top_board.v - Top module cho Tang Nano 4K: chi 3 chan (clk, rst_n, uart_txd).
// Tu dong chay 1 lan nhan dang sau khi nha reset, roi gui "<digit>\r\n" qua UART.
// Nhan nut reset de chay lai.
// ============================================================================
module top_board (
    input  clk,        // 27 MHz
    input  rst_n,      // nut nhan, muc thap = reset
    output uart_txd    // sang PC (UART cua cong USB), 115200 8N1
);
    top_uart #(
        .CLK_FREQ(27_000_000), .BAUD(115200), .AUTO_START(1), .NP(5)
    ) u_top (
        .clk(clk), .rst_n(rst_n), .start_btn(1'b0),
        .uart_txd(uart_txd), .digit(), .result_valid()
    );
endmodule
