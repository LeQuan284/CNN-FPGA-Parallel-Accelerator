#!/bin/bash
# Bien dich + mo phong CNN song song (Icarus Verilog).
# Usage: ./sim.sh [NP] [anh.mem | danh_sach.txt]
#   NP        so MAC dense song song: 1, 2, 5 (mac dinh) hoac 10
#   anh.mem   chay anh nay thay cho mem/image.mem (file hex 784 dong)
#   ds.txt    chay nhieu anh, moi dong: duong_dan.mem [nhan]   (file .txt)
set -e
cd "$(dirname "$0")"
NP=${1:-5}
ARG=$2
python3 scripts/gen_wide_rom.py $NP
iverilog -g2005 -DNP=$NP -o sim_out \
    tb/tb_top.v rtl/top.v rtl/controller.v rtl/dense_engine.v \
    rtl/mac.v rtl/relu.v \
    rtl/image_rom.v rtl/conv_weight_rom.v rtl/conv_bias_rom.v \
    rtl/dense_weight_rom.v rtl/dense_bias_rom.v \
    rtl/pool_ram.v
if [ -z "$ARG" ]; then vvp sim_out ${LABEL:+ +LABEL=$LABEL}
elif [[ "$ARG" == *.txt ]]; then vvp sim_out +LIST="$ARG"
else vvp sim_out +IMG="$ARG" ${LABEL:+ +LABEL=$LABEL}; fi
