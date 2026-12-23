// ============================================================================
// top.v - Bo tang toc CNN: 4 MAC conv + NP MAC dense chay song song.
// Giao dien: clk, rst_n, start, digit, result_valid.
//
// Bo nho (de vua BSRAM cua Tang Nano 4K, ~10 khoi):
//   image_rom 1 khoi, pool_ram 1 khoi, dense_weight_rom NP khoi (moi lane 1 khoi).
// Khong co feature RAM (conv + maxpool gop lai trong controller).
//
// Trong so dense chia NP file mem/dense_w0.mem ... (tao bang scripts/gen_wide_rom.py NP).
// ============================================================================
module top #(
    parameter NP = 5,                                   // MAC dense song song: 1, 2, 5, 10
    parameter IMAGE_MEM_FILE = "image.mem",
    parameter CW_MEM_FILE    = "conv_weights.mem",
    parameter CB_MEM_FILE    = "conv_bias.mem",
    parameter DW_PREFIX      = "dense_w",               // file lane i = {DW_PREFIX, "i.mem"}
    parameter DB_MEM_FILE    = "dense_bias.mem"
)(
    input        clk,
    input        rst_n,
    input        start,
    output [3:0] digit,
    output       result_valid
);
    localparam NF = 4;
    localparam DW_DEPTH = (10/NP) * 676;

    wire [9:0]        img_addr;
    wire [7:0]        img_data;
    wire [3:0]        cw_tap;
    wire [NF*8-1:0]   cw_flat;
    wire [NF*16-1:0]  cb_flat;

    wire              pool_we;
    wire [9:0]        pool_waddr, pool_raddr;
    wire signed [15:0] pool_wdata, pool_rdata;

    wire [12:0]       dw_addr;
    wire [NP*8-1:0]   dw_flat;
    wire [3:0]        db_group;
    wire [NP*16-1:0]  db_flat;

    image_rom #(.ADDR_WIDTH(10), .DATA_WIDTH(8), .DEPTH(784), .MEM_FILE(IMAGE_MEM_FILE))
        u_image_rom (.clk(clk), .addr(img_addr), .dout(img_data));

    conv_weight_rom #(.NF(NF), .TAPS(9), .DATA_WIDTH(8), .MEM_FILE(CW_MEM_FILE))
        u_cw (.clk(clk), .tap(cw_tap), .dout(cw_flat));

    conv_bias_rom #(.NF(NF), .DATA_WIDTH(16), .MEM_FILE(CB_MEM_FILE))
        u_cb (.dout(cb_flat));

    dense_bias_rom #(.NP(NP), .DATA_WIDTH(16), .MEM_FILE(DB_MEM_FILE))
        u_db (.group(db_group), .dout(db_flat));

    pool_ram #(.ADDR_WIDTH(10), .DATA_WIDTH(16), .DEPTH(676)) u_pool_ram (
        .clk(clk), .we(pool_we), .waddr(pool_waddr), .wdata(pool_wdata),
        .raddr(pool_raddr), .rdata(pool_rdata));

    // ten file tung lane (hang so)
    localparam [8*64-1:0] F0 = {DW_PREFIX, "0.mem"};
    localparam [8*64-1:0] F1 = {DW_PREFIX, "1.mem"};
    localparam [8*64-1:0] F2 = {DW_PREFIX, "2.mem"};
    localparam [8*64-1:0] F3 = {DW_PREFIX, "3.mem"};
    localparam [8*64-1:0] F4 = {DW_PREFIX, "4.mem"};
    localparam [8*64-1:0] F5 = {DW_PREFIX, "5.mem"};
    localparam [8*64-1:0] F6 = {DW_PREFIX, "6.mem"};
    localparam [8*64-1:0] F7 = {DW_PREFIX, "7.mem"};
    localparam [8*64-1:0] F8 = {DW_PREFIX, "8.mem"};
    localparam [8*64-1:0] F9 = {DW_PREFIX, "9.mem"};

    genvar i;
    generate for (i = 0; i < NP; i = i + 1) begin : g_dw
        dense_weight_rom #(
            .ADDR_WIDTH(13), .DATA_WIDTH(8), .DEPTH(DW_DEPTH),
            .MEM_FILE(i==0 ? F0 : i==1 ? F1 : i==2 ? F2 : i==3 ? F3 : i==4 ? F4 :
                      i==5 ? F5 : i==6 ? F6 : i==7 ? F7 : i==8 ? F8 : F9)
        ) u_rom (.clk(clk), .addr(dw_addr), .dout(dw_flat[i*8 +: 8]));
    end endgenerate

    controller #(.NF(NF), .NP(NP)) u_controller (
        .clk(clk), .rst_n(rst_n), .start(start),
        .img_addr(img_addr), .img_data(img_data),
        .cw_tap(cw_tap), .cw_flat(cw_flat), .cb_flat(cb_flat),
        .pool_we(pool_we), .pool_waddr(pool_waddr), .pool_wdata(pool_wdata),
        .pool_raddr(pool_raddr), .pool_rdata(pool_rdata),
        .dw_addr(dw_addr), .dw_flat(dw_flat),
        .db_group(db_group), .db_flat(db_flat),
        .digit(digit), .result_valid(result_valid)
    );
endmodule
