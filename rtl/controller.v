// ============================================================================
// controller.v - Controller bo tang toc (nhieu MAC song song), bo nho toi thieu.
//
//  * CONV + RELU + MAXPOOL gop lai: voi moi diem pool (13x13), tinh 4 diem conv
//    cua cua so 2x2, moi diem do 4 MAC (1 MAC/filter) chay song song, ReLU roi
//    giu max. KHONG can feature RAM (tiet kiem BSRAM). Xong cua so thi ghi
//    4 gia tri (4 filter) vao pool_ram, moi chu ky 1 gia tri.
//  * Timing: MAC pipeline 3 tang, dia chi dung bo dem cong don, so sanh argmax pipeline.
//  * DENSE: NP neuron tinh cung luc (NP MAC), chay NUM_CLASSES/NP nhom.
//    Sau moi nhom, so sanh tung lane (running argmax) theo thu tu neuron tang
//    dan (hoa thi lay chi so nho).
//
// pool_ram la 1 RAM phang: dia chi = filter*169 + prow*13 + pcol.
// ============================================================================
module controller #(
    parameter IMG_DIM     = 28,
    parameter KDIM        = 3,
    parameter NF          = 4,      // so filter = so MAC conv song song
    parameter POOL_DIM    = 13,
    parameter NUM_CLASSES = 10,
    parameter NP          = 5,      // so MAC dense song song (chia het NUM_CLASSES)
    parameter PIX_WIDTH   = 8,
    parameter WEIGHT_WIDTH= 8,
    parameter BIAS_WIDTH  = 16,
    parameter ACC_WIDTH   = 24,
    parameter FEAT_WIDTH  = 16,
    parameter DENSE_ACC_WIDTH = 32
)(
    input  clk,
    input  rst_n,
    input  start,

    // image ROM
    output [9:0]                        img_addr,
    input  [PIX_WIDTH-1:0]              img_data,

    // conv weight / bias ROM (NF filter cung luc)
    output [3:0]                        cw_tap,
    input  [NF*WEIGHT_WIDTH-1:0]        cw_flat,
    input  [NF*BIAS_WIDTH-1:0]          cb_flat,

    // pool RAM (1 RAM phang)
    output reg                          pool_we,
    output reg [9:0]                    pool_waddr,
    output reg signed [FEAT_WIDTH-1:0]  pool_wdata,
    output [9:0]                        pool_raddr,
    input  signed [FEAT_WIDTH-1:0]      pool_rdata,

    // dense weight ROM (NP lane) / bias
    output [12:0]                       dw_addr,
    input  [NP*8-1:0]                   dw_flat,
    output [3:0]                        db_group,
    input  [NP*BIAS_WIDTH-1:0]          db_flat,

    output reg [3:0]                    digit,
    output reg                          result_valid
);

    localparam NGROUPS = NUM_CLASSES / NP;
    localparam TAPS    = KDIM*KDIM;
    localparam PSQ     = POOL_DIM*POOL_DIM;   // 169

    localparam S_IDLE        = 4'd0,
               S_CONV_TAP    = 4'd1,
               S_CONV_BIAS   = 4'd2,
               S_CONV_ACC    = 4'd3,
               S_POOL_WRITE  = 4'd4,
               S_POOL_NEXT   = 4'd5,
               S_DENSE_START = 4'd7,
               S_DENSE_WAIT  = 4'd8,
               S_DENSE_CMP   = 4'd9,
               S_DENSE_NEXT  = 4'd10,
               S_ARGMAX      = 4'd11,
               S_DONE        = 4'd12;

    reg [3:0] state;

    // ---------------- vi tri hien tai ----------------
    // Dia chi tinh bang bo dem cong don (khong nhan/chia) de duong to hop ngan.
    reg [3:0] prow, pcol;         // diem pool 0..12
    reg [1:0] win;                // diem conv trong cua so 2x2: win[1]=hang, win[0]=cot
    reg [3:0] tap_idx;            // 0..11 (9..11 = chu ky flush cua MAC pipeline)
    reg [2:0] wl;                 // filter dang ghi vao pool_ram
    reg [9:0] pix_base;           // = orow*28 + ocol cua diem conv hien tai
    reg [7:0] pp;                 // = prow*13 + pcol
    reg [9:0] wptr;               // dia chi ghi pool_ram cua filter wl

    wire [3:0] tap_c  = (tap_idx < TAPS) ? tap_idx : (TAPS-1);

    // do lech dia chi anh cua tap: kr*28 + kc
    reg [6:0] toff;
    always @(*) begin
        case (tap_c)
            4'd0: toff = 7'd0;   4'd1: toff = 7'd1;   4'd2: toff = 7'd2;
            4'd3: toff = 7'd28;  4'd4: toff = 7'd29;  4'd5: toff = 7'd30;
            4'd6: toff = 7'd56;  4'd7: toff = 7'd57;  default: toff = 7'd58;
        endcase
    end

    assign img_addr = pix_base + toff;
    assign cw_tap   = tap_c;

    wire mac_clear = (state == S_CONV_TAP) && (tap_idx == 0);
    wire mac_en    = (state == S_CONV_TAP) && (tap_idx != 0) && (tap_idx <= TAPS);

    wire [NF*ACC_WIDTH-1:0]  conv_acc_flat;
    reg  [NF*ACC_WIDTH-1:0]  cab_flat;          // acc + bias
    wire [NF*FEAT_WIDTH-1:0] relu_flat;
    reg  [NF*FEAT_WIDTH-1:0] pmax_flat;         // max cua cua so 2x2 (>= 0)

    genvar gi;
    generate for (gi = 0; gi < NF; gi = gi + 1) begin : g_conv
        mac #(.DATA_A_WIDTH(PIX_WIDTH+1), .DATA_B_WIDTH(WEIGHT_WIDTH), .ACC_WIDTH(ACC_WIDTH)) u_mac (
            .clk(clk), .rst_n(rst_n), .clear(mac_clear), .en(mac_en),
            .a({1'b0, img_data}),
            .b(cw_flat[gi*WEIGHT_WIDTH +: WEIGHT_WIDTH]),
            .acc(conv_acc_flat[gi*ACC_WIDTH +: ACC_WIDTH])
        );
        relu #(.IN_WIDTH(ACC_WIDTH), .OUT_WIDTH(FEAT_WIDTH)) u_relu (
            .din (cab_flat[gi*ACC_WIDTH +: ACC_WIDTH]),
            .dout(relu_flat[gi*FEAT_WIDTH +: FEAT_WIDTH])
        );
    end endgenerate

    // ---------------- DENSE ----------------
    reg [3:0] grp;
    reg [3:0] lane;
    reg       dense_start;
    wire      dense_done;
    wire [NP*DENSE_ACC_WIDTH-1:0] dense_result_flat;

    reg signed [DENSE_ACC_WIDTH-1:0] max_score;
    reg        [3:0]                 max_digit;

    reg  [3:0] neuron;                         // chi so neuron dang xet (tang dan)
    wire [3:0] cur_neuron = neuron;
    reg  signed [DENSE_ACC_WIDTH-1:0] cmp_score;   // tang so sanh (pipeline)
    reg  [3:0] cmp_neuron;
    reg        cmp_v;
    wire signed [DENSE_ACC_WIDTH-1:0] cur_score =
        dense_result_flat[lane*DENSE_ACC_WIDTH +: DENSE_ACC_WIDTH];

    dense_engine #(
        .IN_COUNT(PSQ*NF), .IN_WIDTH(FEAT_WIDTH), .NP(NP),
        .ACC_WIDTH(DENSE_ACC_WIDTH), .BIAS_WIDTH(BIAS_WIDTH), .W_ADDR_WIDTH(13)
    ) u_dense (
        .clk(clk), .rst_n(rst_n), .start(dense_start), .group(grp),
        .pool_data(pool_rdata), .weight_flat(dw_flat), .bias_flat(db_flat),
        .pool_addr(pool_raddr), .weight_addr(dw_addr), .bias_group(db_group),
        .busy(), .done(dense_done), .result_flat(dense_result_flat)
    );

    // ---------------- Main FSM ----------------
    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            prow <= 0; pcol <= 0; win <= 0; tap_idx <= 0; wl <= 0;
            pix_base <= 0; pp <= 0; wptr <= 0;
            neuron <= 0; cmp_score <= 0; cmp_neuron <= 0; cmp_v <= 1'b0;
            grp <= 0; lane <= 0; dense_start <= 1'b0;
            pool_we <= 1'b0; pool_waddr <= 0; pool_wdata <= 0;
            digit <= 0; result_valid <= 1'b0;
            cab_flat <= 0; pmax_flat <= 0; max_score <= 0; max_digit <= 0;
        end else begin
            pool_we      <= 1'b0;
            dense_start  <= 1'b0;
            result_valid <= 1'b0;

            // tang 2 cua so sanh argmax (chay moi chu ky khi co du lieu)
            cmp_v <= 1'b0;
            if (cmp_v && (cmp_neuron == 0 || cmp_score > max_score)) begin
                max_score <= cmp_score;
                max_digit <= cmp_neuron;
            end

            case (state)
                S_IDLE: if (start) begin
                    prow <= 0; pcol <= 0; win <= 0; tap_idx <= 0;
                    pix_base <= 0; pp <= 0; neuron <= 0;
                    pmax_flat <= 0;
                    grp <= 0; max_score <= 0; max_digit <= 0;
                    state <= S_CONV_TAP;
                end

                // ---- 9 tap + 1 chu ky flush, NF MAC cung luc ----
                S_CONV_TAP: begin
                    if (tap_idx == TAPS+2) state <= S_CONV_BIAS;   // +2: MAC pipeline 3 tang
                    else tap_idx <= tap_idx + 1'b1;
                end

                S_CONV_BIAS: begin
                    for (k = 0; k < NF; k = k + 1)
                        cab_flat[k*ACC_WIDTH +: ACC_WIDTH] <=
                            conv_acc_flat[k*ACC_WIDTH +: ACC_WIDTH] +
                            {{(ACC_WIDTH-BIAS_WIDTH){cb_flat[k*BIAS_WIDTH+BIAS_WIDTH-1]}},
                             cb_flat[k*BIAS_WIDTH +: BIAS_WIDTH]};
                    state <= S_CONV_ACC;
                end

                // ReLU xong (to hop): cap nhat max cua cua so 2x2
                S_CONV_ACC: begin
                    for (k = 0; k < NF; k = k + 1)
                        if (relu_flat[k*FEAT_WIDTH +: FEAT_WIDTH] > pmax_flat[k*FEAT_WIDTH +: FEAT_WIDTH])
                            pmax_flat[k*FEAT_WIDTH +: FEAT_WIDTH] <= relu_flat[k*FEAT_WIDTH +: FEAT_WIDTH];
                    tap_idx <= 0;
                    if (win == 2'd3) begin
                        wl    <= 0;
                        wptr  <= {2'b00, pp};
                        state <= S_POOL_WRITE;
                    end else begin
                        win      <= win + 1'b1;
                        pix_base <= pix_base + ((win == 2'd1) ? 10'd27 : 10'd1);
                        state    <= S_CONV_TAP;
                    end
                end

                // ghi 4 filter vao pool_ram, moi chu ky 1 gia tri
                S_POOL_WRITE: begin
                    pool_we    <= 1'b1;
                    pool_waddr <= wptr;
                    wptr       <= wptr + PSQ;
                    pool_wdata <= pmax_flat[wl*FEAT_WIDTH +: FEAT_WIDTH];
                    if (wl == NF-1) state <= S_POOL_NEXT;
                    else wl <= wl + 1'b1;
                end

                S_POOL_NEXT: begin
                    pmax_flat <= 0;
                    win       <= 0;
                    pp        <= pp + 1'b1;
                    pix_base  <= (pcol == POOL_DIM-1) ? pix_base + 10'd3 : pix_base - 10'd27;
                    if (pcol == POOL_DIM-1) begin
                        pcol <= 0;
                        if (prow == POOL_DIM-1) begin
                            prow <= 0;
                            grp <= 0; max_score <= 0; max_digit <= 0; neuron <= 0;
                            state <= S_DENSE_START;
                        end else begin
                            prow  <= prow + 1'b1;
                            state <= S_CONV_TAP;
                        end
                    end else begin
                        pcol  <= pcol + 1'b1;
                        state <= S_CONV_TAP;
                    end
                end

                // ---- DENSE: NP neuron cung luc ----
                S_DENSE_START: begin
                    dense_start <= 1'b1;
                    state <= S_DENSE_WAIT;
                end

                S_DENSE_WAIT: if (dense_done) begin
                    lane  <= 0;
                    state <= S_DENSE_CMP;
                end

                // chon diem cua lane -> thanh ghi; so sanh o chu ky ke tiep
                S_DENSE_CMP: begin
                    cmp_score  <= cur_score;
                    cmp_neuron <= neuron;
                    cmp_v      <= 1'b1;
                    neuron     <= neuron + 1'b1;
                    if (lane == NP-1) state <= S_DENSE_NEXT;
                    else lane <= lane + 1'b1;
                end

                S_DENSE_NEXT: begin
                    if (grp == NGROUPS-1) state <= S_ARGMAX;
                    else begin
                        grp   <= grp + 1'b1;
                        state <= S_DENSE_START;
                    end
                end

                S_ARGMAX: begin
                    digit <= max_digit;
                    state <= S_DONE;
                end

                S_DONE: begin
                    result_valid <= 1'b1;
                    state <= S_DONE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
