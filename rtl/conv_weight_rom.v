// ============================================================================
// conv_weight_rom.v - Trong so conv: 1 dia chi tap (0..8) -> trong so cua 4 filter cung luc.
// File conv_weights.mem giu bo cuc f*9 + tap. Do tre doc 1 chu ky.
// ============================================================================
module conv_weight_rom #(
    parameter NF         = 4,
    parameter TAPS       = 9,
    parameter DATA_WIDTH = 8,
    parameter MEM_FILE   = "conv_weights.mem"
)(
    input                              clk,
    input      [3:0]                   tap,
    output reg [NF*DATA_WIDTH-1:0]     dout
);
    reg [DATA_WIDTH-1:0] mem [0:NF*TAPS-1];
    initial $readmemh(MEM_FILE, mem);
    integer i;
    always @(posedge clk)
        for (i = 0; i < NF; i = i + 1)
            dout[i*DATA_WIDTH +: DATA_WIDTH] <= mem[i*TAPS + tap];
endmodule

// Bias conv: NF gia tri cung luc (to hop).
