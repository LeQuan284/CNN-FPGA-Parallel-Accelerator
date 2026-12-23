#!/usr/bin/env python3
"""Tach trong so dense thanh NP file "lane" cho ban song song.

NP MAC dense chay cung luc, moi MAC (lane) co 1 ROM 8 bit rieng (de Gowin dat
vao 1 khoi BSRAM moi lane). Lane i giu trong so cua neuron (g*NP + i):
    mem/dense_w<i>.mem, dia chi a = g*676 + k   (g = nhom neuron, k = dau vao)

Dung:  python3 scripts/gen_wide_rom.py [NP]     (NP phai chia het 10, mac dinh 5)
"""
import glob, os, sys

NP = int(sys.argv[1]) if len(sys.argv) > 1 else 5
IN_COUNT, NUM_CLASSES = 676, 10
assert NUM_CLASSES % NP == 0, "NP phai chia het %d" % NUM_CLASSES

here = os.path.dirname(os.path.abspath(__file__))
mem  = os.path.join(here, "..", "mem")
w = [l.strip() for l in open(os.path.join(mem, "dense_weights.mem")) if l.strip()]
assert len(w) == IN_COUNT * NUM_CLASSES, len(w)

for f in glob.glob(os.path.join(mem, "dense_w[0-9].mem")):     # xoa lane cu
    os.remove(f)
for i in range(NP):
    with open(os.path.join(mem, "dense_w%d.mem" % i), "w") as f:
        for g in range(NUM_CLASSES // NP):
            for k in range(IN_COUNT):
                f.write(w[(g*NP + i)*IN_COUNT + k] + "\n")
print("NP=%d -> %d file dense_w*.mem, moi file %d dong x 8 bit" % (NP, NP, (NUM_CLASSES//NP)*IN_COUNT))
