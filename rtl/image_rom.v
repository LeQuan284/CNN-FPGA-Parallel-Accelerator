// ============================================================================
// image_rom.v - Holds one 28x28x1 grayscale input image, 8-bit unsigned/pixel.
// Address = row*28 + col   (row-major, 0..783)
// Loaded from a $readmemh .mem file (hex bytes, one per line).
// ============================================================================
module image_rom #(
    parameter ADDR_WIDTH = 10,
    parameter DATA_WIDTH = 8,
    parameter DEPTH      = 784,
    parameter MEM_FILE   = "image.mem"
)(
    input                        clk,
    input      [ADDR_WIDTH-1:0]  addr,
    output reg [DATA_WIDTH-1:0]  dout
);

    reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    initial $readmemh(MEM_FILE, mem);

    always @(posedge clk)
        dout <= mem[addr];

endmodule
