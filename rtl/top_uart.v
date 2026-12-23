// ============================================================================
// top_uart.v - Top-level cho board: CNN tang toc (song song) + gui ket qua qua UART.
//   - Tu dong start 1 lan sau khi nha reset (AUTO_START=1), hoac nhan nut start.
//   - Khi suy luan xong, gui "<digit>\r\n" qua uart_txd (8N1).
// Luu y: controller dung o S_DONE cho den khi reset, nen muon chay lai thi
//        nhan reset (rst_n) roi chay lai.
// ============================================================================
module top_uart #(
    parameter CLK_FREQ   = 27_000_000,
    parameter BAUD       = 115200,
    parameter AUTO_START = 1,
    parameter NP         = 5,   // so MAC dense song song (1, 2, 5 hoac 10)
    parameter IMAGE_MEM_FILE = "image.mem",
    parameter CW_MEM_FILE    = "conv_weights.mem",
    parameter CB_MEM_FILE    = "conv_bias.mem",
    parameter DW_PREFIX      = "dense_w",
    parameter DB_MEM_FILE    = "dense_bias.mem"
)(
    input        clk,
    input        rst_n,
    input        start_btn,     // muc cao = start (bo qua neu AUTO_START)
    output       uart_txd,
    output [3:0] digit,
    output       result_valid
);

    // dong bo nut start + tao xung start
    reg [1:0] sync;
    reg       auto_done;
    reg       start;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sync      <= 2'b00;
            auto_done <= 1'b0;
            start     <= 1'b0;
        end else begin
            sync  <= {sync[0], start_btn};
            start <= 1'b0;
            if (AUTO_START && !auto_done) begin
                auto_done <= 1'b1;
                start     <= 1'b1;
            end else if (sync == 2'b01) begin
                start <= 1'b1;
            end
        end
    end

    top #(
        .NP(NP), .IMAGE_MEM_FILE(IMAGE_MEM_FILE), .CW_MEM_FILE(CW_MEM_FILE),
        .CB_MEM_FILE(CB_MEM_FILE), .DW_PREFIX(DW_PREFIX), .DB_MEM_FILE(DB_MEM_FILE)
    ) u_cnn (
        .clk(clk), .rst_n(rst_n), .start(start),
        .digit(digit), .result_valid(result_valid)
    );

    uart_result_tx #(.CLK_FREQ(CLK_FREQ), .BAUD(BAUD)) u_uart_result (
        .clk(clk), .rst_n(rst_n),
        .digit(digit), .result_valid(result_valid),
        .uart_txd(uart_txd), .sending()
    );

endmodule
