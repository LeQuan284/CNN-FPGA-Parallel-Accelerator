// ============================================================================
// dense_engine.v - NP neuron dense chay SONG SONG (NP MAC).
//   Ca NP MAC dung chung 1 gia tri pool o moi chu ky; moi MAC nhan trong so
//   cua neuron rieng (lay tu ROM rong). Mot "nhom" g tinh neuron g*NP .. g*NP+NP-1.
//   Pool RAM la 1 RAM phang 676 phan tu (filter-major); dau vao thu k o dia chi k.
//   Dia chi cho mau k duoc dua ra trong khi du lieu mau k-1 duoc cong don (cnt 0..IN_COUNT).
// start: xung 1 chu ky (group dat san). done: xung 1 chu ky, result_flat hop le
// va giu nguyen cho den lan chay ke tiep.
// ============================================================================
module dense_engine #(
    parameter IN_COUNT     = 676,
    parameter IN_WIDTH     = 16,
    parameter NP           = 5,
    parameter ACC_WIDTH    = 32,
    parameter BIAS_WIDTH   = 16,
    parameter W_ADDR_WIDTH = 13
)(
    input                               clk,
    input                               rst_n,
    input                               start,
    input      [3:0]                    group,

    input  signed [IN_WIDTH-1:0]        pool_data,        // tu pool_ram, addr = pool_addr (tre 1 chu ky)
    input      [NP*8-1:0]               weight_flat,      // trong so NP lane (moi lane 1 ROM 8 bit)
    input      [NP*BIAS_WIDTH-1:0]      bias_flat,

    output     [9:0]                    pool_addr,
    output     [W_ADDR_WIDTH-1:0]       weight_addr,      // group*IN_COUNT + k
    output     [3:0]                    bias_group,

    output reg                          busy,
    output reg                          done,
    output reg [NP*ACC_WIDTH-1:0]       result_flat
);

    localparam S_IDLE = 2'd0, S_RUN = 2'd1, S_BIAS = 2'd2, S_DONE = 2'd3;

    reg [1:0]  state;
    reg [9:0]  cnt;                    // 0..IN_COUNT
    reg [9:0]  kaddr;                  // min(cnt, IN_COUNT-1)
    reg [W_ADDR_WIDTH-1:0] waddr_r;     // dia chi trong so (thanh ghi, khong cong to hop)
    reg [NP*BIAS_WIDTH-1:0] bias_r;     // bias chot lai (ROM bias la to hop)
    reg [3:0]  grp;

    wire mac_clear = (state == S_RUN) && (cnt == 0);
    wire mac_en    = (state == S_RUN) && (cnt != 0) && (cnt <= IN_COUNT);

    assign pool_addr   = kaddr;
    assign weight_addr = waddr_r;
    assign bias_group  = grp;

    wire [NP*ACC_WIDTH-1:0] acc_flat;

    genvar i;
    generate for (i = 0; i < NP; i = i + 1) begin : g_mac
        mac #(.DATA_A_WIDTH(IN_WIDTH), .DATA_B_WIDTH(8), .ACC_WIDTH(ACC_WIDTH)) u_mac (
            .clk(clk), .rst_n(rst_n), .clear(mac_clear), .en(mac_en),
            .a(pool_data),
            .b(weight_flat[i*8 +: 8]),
            .acc(acc_flat[i*ACC_WIDTH +: ACC_WIDTH])
        );
    end endgenerate

    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE; cnt <= 0; kaddr <= 0;
            waddr_r <= 0; bias_r <= 0; grp <= 0;
            busy <= 1'b0; done <= 1'b0; result_flat <= 0;
        end else begin
            done   <= 1'b0;
            bias_r <= bias_flat;
            case (state)
                S_IDLE: if (start) begin
                    cnt <= 0; kaddr <= 0;
                    grp   <= group;
                    waddr_r <= group * IN_COUNT;
                    busy  <= 1'b1;
                    state <= S_RUN;
                end
                S_RUN: begin
                    if (cnt == IN_COUNT+2)                  // +2: MAC pipeline 3 tang
                        state <= S_BIAS;
                    else
                        cnt <= cnt + 1'b1;
                    if (kaddr != IN_COUNT-1) begin           // giu nguyen o dia chi cuoi
                        kaddr   <= kaddr + 1'b1;
                        waddr_r <= waddr_r + 1'b1;
                    end
                end
                S_BIAS: begin
                    for (k = 0; k < NP; k = k + 1)
                        result_flat[k*ACC_WIDTH +: ACC_WIDTH] <=
                            acc_flat[k*ACC_WIDTH +: ACC_WIDTH] +
                            {{(ACC_WIDTH-BIAS_WIDTH){bias_r[k*BIAS_WIDTH+BIAS_WIDTH-1]}},
                             bias_r[k*BIAS_WIDTH +: BIAS_WIDTH]};
                    state <= S_DONE;
                end
                S_DONE: begin
                    busy  <= 1'b0;
                    done  <= 1'b1;
                    state <= S_IDLE;
                end
            endcase
        end
    end
endmodule
