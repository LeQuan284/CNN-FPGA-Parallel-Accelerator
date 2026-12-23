// ============================================================================
// dense_weight_rom.v - ROM trong so dense cua 1 lane (8 bit), do tre doc 1 chu ky.
// Dia chi = group*676 + k. Moi lane 1 file (xem scripts/gen_wide_rom.py).
// Viet theo kieu ROM dong bo de Gowin dat vao BSRAM.
// ============================================================================
module dense_weight_rom #(
    parameter ADDR_WIDTH = 13,
    parameter DATA_WIDTH = 8,
    parameter DEPTH      = 1352,
    parameter MEM_FILE   = "dense_w0.mem"
)(
    input                              clk,
    input      [ADDR_WIDTH-1:0]        addr,
    output reg signed [DATA_WIDTH-1:0] dout
);

    reg signed [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    initial $readmemh(MEM_FILE, mem);

    always @(posedge clk)
        dout <= mem[addr];

endmodule
