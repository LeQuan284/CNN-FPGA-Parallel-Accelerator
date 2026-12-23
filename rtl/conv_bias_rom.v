// ============================================================================
// conv_bias_rom.v - Bias conv: 4 gia tri cung luc (to hop).
// ============================================================================
module conv_bias_rom #(
    parameter NF         = 4,
    parameter DATA_WIDTH = 16,
    parameter MEM_FILE   = "conv_bias.mem"
)(
    output [NF*DATA_WIDTH-1:0] dout
);
    reg [DATA_WIDTH-1:0] mem [0:NF-1];
    initial $readmemh(MEM_FILE, mem);
    genvar i;
    generate for (i = 0; i < NF; i = i + 1) begin : g
        assign dout[i*DATA_WIDTH +: DATA_WIDTH] = mem[i];
    end endgenerate
endmodule

// Bias dense: NP gia tri cua nhom neuron "group" (neuron group*NP+i), to hop.
