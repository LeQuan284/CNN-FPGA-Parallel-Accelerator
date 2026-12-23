`timescale 1ns/1ps

module tb_top;
    // =========================================================
    // WAVEFORM - Xuat dang song VCD de xem bang GTKWave
    // =========================================================
    initial begin
        $dumpfile("wave.vcd");
        $dumpvars(0, tb_top);
    end
    reg clk = 0, rst_n = 0, start = 0;
    wire [3:0] digit;
    wire       result_valid;
    always #5 clk = ~clk;

    top #(.NP(`NP),
          .IMAGE_MEM_FILE("mem/image.mem"), .CW_MEM_FILE("mem/conv_weights.mem"),
          .CB_MEM_FILE("mem/conv_bias.mem"), .DW_PREFIX("mem/dense_w"),
          .DB_MEM_FILE("mem/dense_bias.mem"))
        dut (.clk(clk), .rst_n(rst_n), .start(start), .digit(digit), .result_valid(result_valid));

    // thu 10 diem dense moi khi controller so sanh (S_DENSE_CMP)
    integer scores [0:9];
    always @(posedge clk)
        if (dut.u_controller.state == dut.u_controller.S_DENSE_CMP)
            scores[dut.u_controller.cur_neuron] = dut.u_controller.cur_score;

    reg [8*200-1:0] img_path, list_path, line_buf, one_path;
    integer fd, r, n, label, total, labeled, correct, cycles, i;

    // chay 1 anh: nap anh, reset, start, cho ket qua, in ket qua
    task run_image;
        input [8*200-1:0] path;
        input integer     lbl;          // -1 neu khong co nhan
        begin
            $readmemh(path, dut.u_image_rom.mem);
            rst_n = 0; start = 0;
            repeat (4) @(posedge clk);
            rst_n = 1;
            repeat (2) @(posedge clk);
            start = 1; @(posedge clk); start = 0;
            cycles = 0;
            while (!result_valid && cycles < 2000000) begin
                @(posedge clk);
                cycles = cycles + 1;
            end
            total = total + 1;
            if (!result_valid) begin
                $display("[%0s] FAIL: timeout", path);
            end else begin
                $write("[%0s] du doan = %0d  (%0d chu ky)  diem:", path, digit, cycles);
                for (i = 0; i < 10; i = i + 1) $write(" %0d", $signed(scores[i]));
                if (lbl >= 0) begin
                    labeled = labeled + 1;
                    if (digit == lbl) begin correct = correct + 1; $display("  | nhan %0d: DUNG", lbl); end
                    else $display("  | nhan %0d: SAI", lbl);
                end else
                    $display("");
            end
            repeat (4) @(posedge clk);
        end
    endtask

    initial begin
        total = 0; labeled = 0; correct = 0;
        for (i = 0; i < 10; i = i + 1) scores[i] = 0;
        #20;

        if ($value$plusargs("LIST=%s", list_path)) begin
            fd = $fopen(list_path, "r");
            if (fd == 0) begin $display("ERROR: khong mo duoc %0s", list_path); $finish; end
            while (!$feof(fd)) begin
                line_buf = 0;
                r = $fgets(line_buf, fd);
                label = -1;
                n = $sscanf(line_buf, "%s %d", one_path, label);
                if (n >= 1) run_image(one_path, (n >= 2) ? label : -1);
            end
            $fclose(fd);
        end else begin
            label = -1;
            if (!$value$plusargs("IMG=%s", img_path)) img_path = "mem/image.mem";
            if ($value$plusargs("LABEL=%d", label)) ;
            run_image(img_path, label);
        end

        if (labeled > 0)
            $display("Tong ket: %0d / %0d anh co nhan du doan dung (tong %0d anh chay)", correct, labeled, total);
        if (labeled > 0 && correct != labeled) $display("FAIL");
        else if (total > 0)                    $display("DONE");
        $finish;
    end

    initial begin #2_000_000_000; $display("FAIL: global timeout"); $finish; end
endmodule
