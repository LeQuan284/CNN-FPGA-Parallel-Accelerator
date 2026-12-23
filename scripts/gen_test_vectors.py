#!/usr/bin/env python3
"""
Generates random (but reproducible) test .mem files for the CNN FPGA project,
and computes the exact expected output using the SAME integer arithmetic and
address/flatten ordering as the RTL, so it can be used as a golden reference
in simulation (tb_top.v prints the digit; this script prints the expected one).

This is for functional verification of the RTL datapath only (not a trained
model). To deploy a real trained TensorFlow/Keras model, use gen_mem.py
instead, which quantizes real weights to the same integer format.
"""
import numpy as np

np.random.seed(42)

IMG_DIM     = 28
KDIM        = 3
NUM_FILTERS = 4
CONV_DIM    = IMG_DIM - KDIM + 1      # 26
POOL_DIM    = CONV_DIM // 2           # 13
FLAT_COUNT  = NUM_FILTERS * POOL_DIM * POOL_DIM  # 676
NUM_CLASSES = 10

FEAT_WIDTH  = 16   # signed, saturating ReLU output width
ACC_WIDTH   = 24   # conv accumulator width (signed)
DENSE_ACC_WIDTH = 32

def to_hex(val, bits):
    mask = (1 << bits) - 1
    return format(val & mask, 'x').rjust(bits // 4, '0')

def sat_relu(x, out_bits):
    if x < 0:
        return 0
    maxv = (1 << (out_bits - 1)) - 1
    return min(x, maxv)

# ---------------------------------------------------------------------------
# Random test data (small ranges so numbers stay easy to sanity check)
# ---------------------------------------------------------------------------
image = np.random.randint(0, 256, size=(IMG_DIM, IMG_DIM), dtype=np.int64)          # unsigned pixel 0..255
conv_w = np.random.randint(-8, 9, size=(NUM_FILTERS, KDIM, KDIM), dtype=np.int64)     # signed small weights
conv_b = np.random.randint(-50, 51, size=(NUM_FILTERS,), dtype=np.int64)

dense_w = np.random.randint(-4, 5, size=(NUM_CLASSES, FLAT_COUNT), dtype=np.int64)
dense_b = np.random.randint(-100, 101, size=(NUM_CLASSES,), dtype=np.int64)

# ---------------------------------------------------------------------------
# Reference forward pass (integer, matches hardware exactly)
# ---------------------------------------------------------------------------
feature = np.zeros((NUM_FILTERS, CONV_DIM, CONV_DIM), dtype=np.int64)
for f in range(NUM_FILTERS):
    for orow in range(CONV_DIM):
        for ocol in range(CONV_DIM):
            acc = 0
            for kr in range(KDIM):
                for kc in range(KDIM):
                    acc += int(image[orow+kr, ocol+kc]) * int(conv_w[f, kr, kc])
            acc += int(conv_b[f])
            feature[f, orow, ocol] = sat_relu(acc, FEAT_WIDTH)

pool = np.zeros((NUM_FILTERS, POOL_DIM, POOL_DIM), dtype=np.int64)
for f in range(NUM_FILTERS):
    for pr in range(POOL_DIM):
        for pc in range(POOL_DIM):
            window = [
                feature[f, 2*pr+0, 2*pc+0],
                feature[f, 2*pr+0, 2*pc+1],
                feature[f, 2*pr+1, 2*pc+0],
                feature[f, 2*pr+1, 2*pc+1],
            ]
            pool[f, pr, pc] = max(window)

# flatten in the SAME channel-first order the hardware uses: f, row, col
flat = pool.reshape(NUM_FILTERS * POOL_DIM * POOL_DIM)   # index = f*169+row*13+col automatically

dense_out = np.zeros((NUM_CLASSES,), dtype=np.int64)
for n in range(NUM_CLASSES):
    s = int(np.dot(flat.astype(np.int64), dense_w[n].astype(np.int64)))
    s += int(dense_b[n])
    dense_out[n] = s

expected_digit = int(np.argmax(dense_out))

print("Expected dense outputs:", dense_out.tolist())
print("Expected digit:", expected_digit)

# ---------------------------------------------------------------------------
# Write .mem files (hex, $readmemh format: one value per line)
# ---------------------------------------------------------------------------
import os
outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mem")

with open(f"{outdir}/image.mem", "w") as fp:
    for r in range(IMG_DIM):
        for c in range(IMG_DIM):
            fp.write(to_hex(int(image[r, c]), 8) + "\n")

with open(f"{outdir}/conv_weights.mem", "w") as fp:
    for f in range(NUM_FILTERS):
        for kr in range(KDIM):
            for kc in range(KDIM):
                fp.write(to_hex(int(conv_w[f, kr, kc]), 8) + "\n")

with open(f"{outdir}/conv_bias.mem", "w") as fp:
    for f in range(NUM_FILTERS):
        fp.write(to_hex(int(conv_b[f]), 16) + "\n")

with open(f"{outdir}/dense_weights.mem", "w") as fp:
    for n in range(NUM_CLASSES):
        for k in range(FLAT_COUNT):
            fp.write(to_hex(int(dense_w[n, k]), 8) + "\n")

with open(f"{outdir}/dense_bias.mem", "w") as fp:
    for n in range(NUM_CLASSES):
        fp.write(to_hex(int(dense_b[n]), 16) + "\n")

with open(f"{outdir}/expected.txt", "w") as fp:
    fp.write(str(expected_digit) + "\n")

# debug dumps for RTL bring-up comparison
with open(f"{outdir}/debug_feature.txt", "w") as fp:
    for f in range(NUM_FILTERS):
        for r in range(CONV_DIM):
            for c in range(CONV_DIM):
                fp.write(str(int(feature[f, r, c])) + "\n")

with open(f"{outdir}/debug_pool_flat.txt", "w") as fp:
    for v in flat.tolist():
        fp.write(str(int(v)) + "\n")

with open(f"{outdir}/debug_dense_out.txt", "w") as fp:
    for v in dense_out.tolist():
        fp.write(str(int(v)) + "\n")

print("Wrote .mem files to", outdir)
