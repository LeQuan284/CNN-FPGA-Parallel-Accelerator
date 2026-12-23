// ============================================================================
// uart_tx.v - UART transmitter, 8N1 (1 start bit, 8 data bits LSB first, 1 stop)
//   CLK_FREQ : tan so clock (Tang Nano 4K: 27 MHz)
//   BAUD     : toc do baud
// Cach dung: dua data vao, bat send = 1 trong 1 chu ky khi busy = 0.
// ============================================================================
module uart_tx #(
    parameter CLK_FREQ = 27_000_000,
    parameter BAUD     = 115200
)(
    input            clk,
    input            rst_n,
    input      [7:0] data,
    input            send,    // xung 1 chu ky: bat dau gui "data"
    output           busy,    // 1 khi dang gui
    output reg       tx       // chan TX (idle = 1)
);

    localparam integer CLKS_PER_BIT = (CLK_FREQ + BAUD/2) / BAUD;  // lam tron
    localparam CW = 16;

    localparam S_IDLE  = 2'd0,
               S_START = 2'd1,
               S_DATA  = 2'd2,
               S_STOP  = 2'd3;

    reg [1:0]    state;
    reg [CW-1:0] clk_cnt;
    reg [2:0]    bit_idx;
    reg [7:0]    shreg;

    assign busy = (state != S_IDLE);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state   <= S_IDLE;
            clk_cnt <= 0;
            bit_idx <= 0;
            shreg   <= 8'd0;
            tx      <= 1'b1;
        end else begin
            case (state)
                S_IDLE: begin
                    tx      <= 1'b1;
                    clk_cnt <= 0;
                    bit_idx <= 0;
                    if (send) begin
                        shreg <= data;
                        state <= S_START;
                    end
                end

                S_START: begin
                    tx <= 1'b0;
                    if (clk_cnt == CLKS_PER_BIT-1) begin
                        clk_cnt <= 0;
                        state   <= S_DATA;
                    end else
                        clk_cnt <= clk_cnt + 1'b1;
                end

                S_DATA: begin
                    tx <= shreg[bit_idx];
                    if (clk_cnt == CLKS_PER_BIT-1) begin
                        clk_cnt <= 0;
                        if (bit_idx == 3'd7) begin
                            bit_idx <= 0;
                            state   <= S_STOP;
                        end else
                            bit_idx <= bit_idx + 1'b1;
                    end else
                        clk_cnt <= clk_cnt + 1'b1;
                end

                S_STOP: begin
                    tx <= 1'b1;
                    if (clk_cnt == CLKS_PER_BIT-1) begin
                        clk_cnt <= 0;
                        state   <= S_IDLE;
                    end else
                        clk_cnt <= clk_cnt + 1'b1;
                end
            endcase
        end
    end

endmodule
