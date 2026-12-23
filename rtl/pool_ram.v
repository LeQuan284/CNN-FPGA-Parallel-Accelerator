// ============================================================================
// pool_ram.v - Stores maxpool output feature maps (flattened input to dense).
// Address = f*(POOL_DIM*POOL_DIM) + prow*POOL_DIM + pcol
// Default: 4 filters x 13x13 = 676 words, 16-bit signed.
// This address order is "channel-first" flatten (f, row, col) - the
// dense_weight_rom.mem exported from Python MUST use the same flatten
// order (see scripts/gen_mem.py) or the dense layer results will be wrong.
// ============================================================================
module pool_ram #(
    parameter ADDR_WIDTH = 10,
    parameter DATA_WIDTH = 16,
    parameter DEPTH      = 676
)(
    input                               clk,
    input                               we,
    input      [ADDR_WIDTH-1:0]         waddr,
    input  signed [DATA_WIDTH-1:0]      wdata,
    input      [ADDR_WIDTH-1:0]         raddr,
    output reg signed [DATA_WIDTH-1:0]  rdata
);

    reg signed [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    always @(posedge clk) begin
        if (we)
            mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end

endmodule
