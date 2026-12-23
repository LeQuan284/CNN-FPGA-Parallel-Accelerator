// ============================================================================
// dense_bias_rom.v - Bias dense: NP gia tri cua nhom neuron "group" (neuron group*NP+i), to hop.
// ============================================================================
module dense_bias_rom #(
    parameter NP         = 5,
    parameter DATA_WIDTH = 16,
    parameter MEM_FILE   = "dense_bias.mem"
)(
    input      [3:0]            group,
    output [NP*DATA_WIDTH-1:0]  dout
);
    reg [DATA_WIDTH-1:0] mem [0:9];
    initial $readmemh(MEM_FILE, mem);
    genvar i;
    generate for (i = 0; i < NP; i = i + 1) begin : g
        assign dout[i*DATA_WIDTH +: DATA_WIDTH] = mem[group*NP + i];
    end endgenerate
endmodule

// Trong so dense dang rong: moi dia chi chua NP trong so (xem scripts/gen_wide_rom.py).
