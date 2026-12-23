// ============================================================================
// mac.v - Signed multiply-accumulate, PIPELINE 3 TANG de tang Fmax.
//   Bo nhan a*b duoc tach theo 2 nibble cua b (b la so 8 bit co dau):
//     a*b = a*b_lo + (a*b_hi << 4)      b_lo = b[3:0] (khong dau), b_hi = b[7:4] (co dau)
//   tang 1: pp_lo <= a*b_lo ; pp_hi <= a*b_hi        (2 phep nhan nho x 4 bit)
//   tang 2: prod  <= pp_lo + (pp_hi << 4)
//   tang 3: acc   <= acc + prod
// Do tre tu luc a,b vao den luc acc cap nhat: 3 chu ky (controller them cho du).
// clear dat acc = 0 ngay (khong qua pipeline). Chi ho tro DATA_B_WIDTH = 8.
// ============================================================================
module mac #(
    parameter DATA_A_WIDTH = 16,
    parameter DATA_B_WIDTH = 8,
    parameter ACC_WIDTH    = 32
)(
    input                               clk,
    input                               rst_n,
    input                               clear,
    input                               en,
    input  signed [DATA_A_WIDTH-1:0]    a,
    input  signed [DATA_B_WIDTH-1:0]    b,
    output reg signed [ACC_WIDTH-1:0]   acc
);

    localparam PW = DATA_A_WIDTH + 5;                 // do rong tich rieng

    wire signed [4:0] b_lo = {1'b0, b[3:0]};          // 0..15
    wire signed [3:0] b_hi = b[7:4];                  // -8..7

    reg signed [PW-1:0]                        pp_lo, pp_hi;
    reg signed [DATA_A_WIDTH+DATA_B_WIDTH-1:0] prod;
    reg                                        en1, en2;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pp_lo <= 0; pp_hi <= 0; prod <= 0;
            en1 <= 1'b0; en2 <= 1'b0;
            acc <= {ACC_WIDTH{1'b0}};
        end else begin
            pp_lo <= a * b_lo;
            pp_hi <= a * b_hi;
            prod  <= pp_lo + (pp_hi <<< 4);
            en1   <= en;
            en2   <= en1;
            if (clear)
                acc <= {ACC_WIDTH{1'b0}};
            else if (en2)
                acc <= acc + prod;
        end
    end

endmodule
