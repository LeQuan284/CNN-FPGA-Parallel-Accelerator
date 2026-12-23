`timescale 1ns/1ps
// Testbench: chay top_uart, thu 3 byte tu uart_txd va so voi expected.txt.
// Dung CLK_FREQ nho de mo phong nhanh (clk 100 MHz, BAUD 5 Mbps -> 20 clk/bit).
module tb_top_uart;
    localparam CLK_FREQ = 100_000_000;
    localparam BAUD     = 5_000_000;
    localparam BIT_NS   = 1_000_000_000 / BAUD;   // 200 ns

    reg clk = 0, rst_n = 0, start_btn = 0;
    wire uart_txd, result_valid;
    wire [3:0] digit;
    integer expected_digit, fd, r, k, b;
    reg [7:0] rx [0:2];
    reg [7:0] byte_r;

    always #5 clk = ~clk;

    top_uart #(
        .CLK_FREQ(CLK_FREQ), .BAUD(BAUD), .AUTO_START(1), .NP(5),
        .IMAGE_MEM_FILE("mem/image.mem"), .CW_MEM_FILE("mem/conv_weights.mem"),
        .CB_MEM_FILE("mem/conv_bias.mem"),
        .DB_MEM_FILE("mem/dense_bias.mem"), .DW_PREFIX("mem/dense_w")
    ) dut (.clk(clk), .rst_n(rst_n), .start_btn(start_btn),
           .uart_txd(uart_txd), .digit(digit), .result_valid(result_valid));

    initial begin
        $dumpfile("wave_uart.vcd");
        $dumpvars(0, tb_top_uart);
        fd = $fopen("mem/expected.txt", "r");
        r = $fscanf(fd, "%d", expected_digit);
        $fclose(fd);
        #50 rst_n = 1;

        for (k = 0; k < 3; k = k + 1) begin
            @(negedge uart_txd);              // start bit
            #(BIT_NS + BIT_NS/2);             // giua bit data 0
            for (b = 0; b < 8; b = b + 1) begin
                byte_r[b] = uart_txd;
                #(BIT_NS);
            end
            if (uart_txd !== 1'b1) $display("FAIL: stop bit sai (byte %0d)", k);
            rx[k] = byte_r;
        end

        $display("UART nhan: 0x%02h 0x%02h 0x%02h  (digit = '%0s')", rx[0], rx[1], rx[2], rx[0]);
        if (rx[0] == 8'h30 + expected_digit && rx[1] == 8'h0D && rx[2] == 8'h0A)
            $display("PASS: UART gui dung digit %0d", expected_digit);
        else
            $display("FAIL: mong doi '%0d\\r\\n'", expected_digit);
        $finish;
    end

    initial begin #400_000_000; $display("FAIL: timeout"); $finish; end
endmodule
