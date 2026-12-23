// ============================================================================
// relu.v - Combinational ReLU with saturation/truncation to OUT_WIDTH
//   dout = 0                if din < 0
//   dout = MAX               if din > max representable positive OUT_WIDTH value
//   dout = din (truncated)   otherwise
// ============================================================================
module relu #(
    parameter IN_WIDTH  = 24,
    parameter OUT_WIDTH = 16
)(
    input  signed [IN_WIDTH-1:0]  din,
    output reg signed [OUT_WIDTH-1:0] dout
);

    localparam signed [IN_WIDTH-1:0] MAXV = (1 <<< (OUT_WIDTH-1)) - 1;

    always @(*) begin
        if (din[IN_WIDTH-1])          // negative -> clamp to 0
            dout = {OUT_WIDTH{1'b0}};
        else if (din > MAXV)          // overflow -> saturate
            dout = {1'b0, {(OUT_WIDTH-1){1'b1}}};
        else
            dout = din[OUT_WIDTH-1:0];
    end

endmodule
