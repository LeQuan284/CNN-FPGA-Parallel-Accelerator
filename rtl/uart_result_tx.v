// ============================================================================
// uart_result_tx.v - Khi result_valid len 1 (canh len), gui ket qua qua UART:
//     <ky tu digit>  '\r'  '\n'      vi du: "7\r\n"
// digit duoc chot lai luc bat dau gui nen khong bi doi giua chung.
// ============================================================================
module uart_result_tx #(
    parameter CLK_FREQ = 27_000_000,
    parameter BAUD     = 115200
)(
    input        clk,
    input        rst_n,
    input  [3:0] digit,
    input        result_valid,
    output       uart_txd,
    output       sending
);

    wire       tx_busy;
    reg        tx_send;
    reg  [7:0] tx_data;

    uart_tx #(.CLK_FREQ(CLK_FREQ), .BAUD(BAUD)) u_uart_tx (
        .clk(clk), .rst_n(rst_n),
        .data(tx_data), .send(tx_send),
        .busy(tx_busy), .tx(uart_txd)
    );

    reg       rv_d;
    reg [3:0] digit_l;
    reg [1:0] idx;          // 0: digit, 1: CR, 2: LF
    reg       active;

    assign sending = active;

    localparam S_IDLE = 1'b0, S_SEND = 1'b1;
    reg st;
    reg wait_busy;           // doi uart_tx nhan lenh (busy len) truoc khi xet tiep

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rv_d      <= 1'b0;
            digit_l   <= 4'd0;
            idx       <= 2'd0;
            active    <= 1'b0;
            tx_send   <= 1'b0;
            tx_data   <= 8'd0;
            st        <= S_IDLE;
            wait_busy <= 1'b0;
        end else begin
            rv_d    <= result_valid;
            tx_send <= 1'b0;

            case (st)
                S_IDLE: begin
                    if (result_valid && !rv_d) begin   // canh len
                        digit_l <= digit;
                        idx     <= 2'd0;
                        active  <= 1'b1;
                        st      <= S_SEND;
                    end
                end

                S_SEND: begin
                    if (wait_busy) begin
                        if (tx_busy) wait_busy <= 1'b0;
                    end else if (!tx_busy && !tx_send) begin
                        if (idx == 2'd3) begin
                            active <= 1'b0;
                            st     <= S_IDLE;
                        end else begin
                            case (idx)
                                2'd0:    tx_data <= 8'h30 + {4'd0, digit_l};  // '0'..'9'
                                2'd1:    tx_data <= 8'h0D;                    // CR
                                default: tx_data <= 8'h0A;                    // LF
                            endcase
                            tx_send   <= 1'b1;
                            wait_busy <= 1'b1;
                            idx       <= idx + 1'b1;
                        end
                    end
                end
            endcase
        end
    end

endmodule
