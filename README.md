# cnn_fpga — MNIST-style CNN Digit Classifier (parallel accelerator) in Verilog

A synthesizable CNN accelerator for 28x28 grayscale digit classification
(Tang Nano 4K / Gowin). Several MACs run in parallel. The result is also sent
over UART.

```
28x28x1 input
     │
Conv 3x3, 4 filters   (valid padding -> 26x26x4)     4 MACs in parallel (1 per filter)
     │
ReLU                                                  conv + ReLU + maxpool are fused,
     │                                                no feature map is stored
MaxPool 2x2            (-> 13x13x4)
     │
Flatten                (-> 676)
     │
Dense 676 -> 10                                       NP MACs in parallel (NP neurons at a time)
     │
Argmax                  -> digit (0..9)  -> UART
```

## Directory layout

```
cnn_fpga/
├── rtl/
│   ├── top_uart.v          board-level top: CNN + UART  (set this as the top module)
│   ├── top.v               CNN accelerator: wires ROMs / RAM banks / controller
│   ├── controller.v        main FSM: conv -> relu -> maxpool -> dense -> argmax
│   ├── dense_engine.v      NP dense neurons at the same time (NP MACs)
│   ├── mac.v               signed multiply-accumulate unit
│   ├── relu.v              saturating ReLU
│   ├── image_rom.v         28x28 input image
│   ├── conv_weight_rom.v   conv weights, 4 filters read at once
│   ├── conv_bias_rom.v     4 conv biases
│   ├── dense_weight_rom.v  dense weights of ONE lane (8-bit ROM); NP instances
│   ├── dense_bias_rom.v    NP dense biases per neuron group
│   ├── pool_ram.v          pooled output, 676 x 16 bit (1 RAM)
│   ├── uart_tx.v           UART transmitter (8N1)
│   └── uart_result_tx.v    sends "<digit>\r\n" when result_valid rises
├── tb/
│   ├── tb_top.v            predicts any image (+ list of images), prints digit and 10 scores
│   └── tb_top_uart.v       receives the UART bytes, checks digit
├── mem/                    $readmemh files (hex, one value per line)
│   ├── image.mem, conv_weights.mem, conv_bias.mem, dense_weights.mem, dense_bias.mem
│   ├── dense_w0.mem ...    dense weights split per lane, made from dense_weights.mem (see below)
│   └── expected.txt, debug_*.txt   Python reference for the default image (optional)
├── scripts/
│   ├── gen_test_vectors.py random test vectors + expected results
│   ├── gen_mem.py          exports a trained Keras model into .mem files
│   └── gen_wide_rom.py     splits dense_weights.mem into NP lane files
├── images/                 sample images + list.txt for the testbench
├── sim.sh                  compile + simulate the CNN
└── sim_uart.sh             compile + simulate CNN + UART
```

## How the parallel datapath works

| Stage | What runs in parallel |
|-------|-----------------------|
| Conv + ReLU + MaxPool (fused) | 4 MACs, one per filter. For each pooled pixel (13x13) the 4 conv outputs of its 2x2 window are computed one after another (about 12 cycles each); every one gives 4 filter outputs at once, ReLU is applied and the running max is kept. Then the 4 pooled values are written into `pool_ram`. No feature map is stored. |
| Dense | NP MACs. All share the same pool value; each has the weights of its own neuron (every lane has its own 8-bit ROM). 10/NP groups run one after another. |
| Argmax | After each group, the NP scores are compared one per cycle in neuron order (running argmax). Ties pick the lower index. |

`NP` is a parameter of `top` / `top_uart` and must divide 10 (1, 2, 5 or 10).
Total MACs = 4 + NP.

Cycles for one inference (simulation):

| NP | Cycles |
|----|--------|
| 1  | 17172 |
| 2  | 13747 |
| 5 (default) | 11692 |
| 10 | 11007 |

The conv layer is the main cost, so NP larger than 5 gives little extra.
For reference, the old single-MAC sequential design needed 44013 cycles.

## Memory budget (Tang Nano 4K)

GW1NSR-4C has about 10 BSRAM blocks (18 Kb each). The design only uses:

| Memory | Size | BSRAM blocks |
|--------|------|--------------|
| image_rom | 784 x 8 | 1 |
| pool_ram | 676 x 16 | 1 |
| dense_weight_rom (NP lanes, 10/NP*676 x 8 each) | NP=5: 5 x (1352 x 8) | 5 |
| conv weights/bias, dense bias | tiny | LUT |

So NP=5 needs about 7 blocks. NP=10 would need 10 + 2 and does not fit;
NP=2 needs 4 for dense (2 per lane) + 2. (Block counts are estimates; confirm
in the Gowin synthesis report.)

Timing (Fmax): to keep the longest combinational path short, the MAC is a
3-stage pipeline (two small partial products `a*b_lo`, `a*b_hi` -> add -> accumulate; the
first Gowin report showed the 9x8 multiplier built from LUTs at 23.4 MHz), addresses are
produced by running counters (no multiplier/divider in the address path), and
the argmax comparison is pipelined. This costs about 13% more cycles than the
unpipelined version but raises Fmax. If Fmax is still below the clock, send the critical path from the
Gowin timing report.

Memory timing: all ROM/RAM have 1-cycle synchronous read; each loop presents
the address for sample `k` while consuming the data of sample `k-1`.

## Simulating

Requires Icarus Verilog (`iverilog`/`vvp`) and Python 3.

```bash
./sim.sh                       # predict mem/image.mem (edit the file, run again), NP = 5
./sim.sh 2                     # other NP: 1, 2, 5, 10
./sim.sh 5 my_image.mem        # predict any image (hex file, 784 lines)
./sim.sh 5 images/list.txt     # predict many images in one run
./sim_uart.sh                  # CNN + UART
```

The testbench (`tb/tb_top.v`) does not need any reference file: it loads the
image, runs the CNN, and prints the predicted digit, the cycle count and the
10 dense scores. If a label is known it also prints DUNG/SAI (correct/wrong):
- single run: `LABEL=5 ./sim.sh` (no label = just print the prediction);
- `LABEL=3 ./sim.sh 5 my_image.mem`: label given on the command line;
- list file: one image per line, `path.mem [label]` (label is optional); a
  summary "N / M correct" is printed at the end.

`sim.sh` first rebuilds the lane files `mem/dense_w*.mem` for the chosen NP.
The weights always come from `mem/*.mem`, so after changing weights run
`./sim.sh` (or `scripts/gen_wide_rom.py`) again. The folder `images/` has a few
sample images and `images/list.txt` as an example.

To make a new random test case (new weights + image + expected):

```bash
python3 scripts/gen_test_vectors.py
./sim.sh
```

## Dense weight files (lanes)

The parallel dense layer reads NP weights per cycle, so `dense_weights.mem`
is split: lane `i` keeps the weights of neurons `g*NP+i` (address `g*676+k`)
in `mem/dense_w<i>.mem`.

```bash
python3 scripts/gen_wide_rom.py 5      # writes mem/dense_w0.mem ... dense_w4.mem
```

Run it again whenever `dense_weights.mem` or NP changes, **before synthesis**.
Use the same NP in the script and in the `NP` parameter. The file names come
from the parameter `DW_PREFIX` (default `"dense_w"`, so `dense_w0.mem` ...).

## UART output

`top_uart.v` starts one inference automatically after reset is released
(`AUTO_START=1`), or on a rising edge of `start_btn`. When `result_valid`
rises, it sends 3 bytes: the ASCII digit (`'0'+digit`), `\r`, `\n`.

| Parameter    | Default      | Meaning                      |
|--------------|--------------|------------------------------|
| `CLK_FREQ`   | 27_000_000   | Tang Nano 4K clock (Hz)      |
| `BAUD`       | 115200       | UART speed, 8N1              |
| `AUTO_START` | 1            | start once after reset       |
| `NP`         | 5            | dense MACs in parallel       |

Ports: `clk`, `rst_n`, `start_btn`, `uart_txd`, `digit`, `result_valid`.
Assign the pins in your `.cst` file and open a serial terminal at 115200 8N1.
The controller stays in `S_DONE` until reset, so press reset to run again.

## Using it in a Gowin project

1. Add all files in `rtl/` to the project; set `top_board` as the top module (3 pins: clk, rst_n, uart_txd; pins in `constraints/tangnano4k.cst`).
2. Make sure the `.mem` file names/paths match the parameters of `top_uart`
   (including the lane files `dense_w0.mem` ... `dense_w<NP-1>.mem`).
3. Assign pins for `clk`, `rst_n`, `uart_txd` (and `start_btn`).
4. After synthesis, check multiplier/BSRAM usage. If it does not fit, lower NP.

## Deploying a real trained model

This project's `scripts/gen_mem.py` is tailored to a training script with
exactly this topology (Conv2D must NOT bake in its own activation — apply
ReLU as a separate layer so the raw Conv2D weights can be extracted):

```python
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(4, 3, padding="valid", activation=None, use_bias=True),
    tf.keras.layers.ReLU(),
    tf.keras.layers.MaxPooling2D(2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(10, activation=None, use_bias=True),  # linear logits
])
# trained with SparseCategoricalCrossentropy(from_logits=True); argmax(logits)
# == argmax(softmax(logits)), so no softmax layer is needed at inference.
```

Two subtleties this script handles that a naive weight dump would get wrong:

1. **Training normalizes pixels to `[0,1]` (`x/255.0`), but hardware feeds
   the MAC raw 8-bit pixels (0..255)** — there's no divider in the RTL.
   Since `255 * pixel_float == pixel_int`, this is an implicit x255 gain
   that must be folded into the weight/bias quantization scale
   (`feature_scale = conv_weight_scale * 255`), otherwise every conv
   accumulator would be computed at the wrong scale and biases would be
   added incorrectly.
2. **Keras' `Flatten()` order (`h*W*C+w*C+c`) differs from this
   hardware's channel-first `pool_ram` order (`c*H*W+h*W+w`)** — the
   Dense layer's weight rows are reordered to match before quantization
   (independently verified against a NumPy transpose reference).

Usage (run from `scripts/`, with your trained model in the same directory
or pass a path):

```bash
python3 gen_mem.py --model digit_model.keras --out ../mem --test_index 0
```

What it does:
- Quantizes conv weights to int8 and dense weights to int8 (biases to
  int16), matching the RTL's ROM widths.
- **Calibrates** the conv weight scale using the real pre-ReLU activation
  distribution over MNIST test images (via the actual Keras layer, so
  it's numerically exact) to avoid saturating the 16-bit `feature_ram`.
- Writes `conv_weights.mem`, `conv_bias.mem`, `dense_weights.mem`,
  `dense_bias.mem`, and (if `--test_index >= 0`) `image.mem` +
  `expected.txt` for that MNIST test image, ready to run straight through
  `./sim.sh` on real hardware-equivalent data (`sim.sh` rebuilds
  the lane files `dense_w*.mem` automatically; for synthesis run
  `python3 scripts/gen_wide_rom.py 5` yourself).
- Runs a **fully-vectorized NumPy replica of the hardware's integer
  datapath** (same saturating ReLU, same maxpool, same flatten order)
  over a few thousand MNIST test images and prints:
  - the float model's accuracy,
  - the quantized/hardware-integer model's accuracy,
  - and the agreement rate between the two (isolates quantization-only
    accuracy loss from the model's own error rate).

Useful flags: `--calib_samples` (default 500), `--saturation_target`
(default 0.9, i.e. use up to 90% of the int16 feature range before
clipping), `--eval_samples` (default 2000).

Note: post-training quantization always introduces some accuracy loss vs
the float model; the printed agreement rate tells you exactly how much
for your trained weights. For best fidelity, consider quantization-aware
training upstream.


## Sizing reference (default parameters)

| Signal            | Width         | Range                          |
|--------------------|---------------|--------------------------------|
| image pixel        | 8-bit unsigned| 0..255                          |
| conv weight        | 8-bit signed  | -128..127                      |
| conv bias          | 16-bit signed |                                 |
| conv accumulator   | 24-bit signed | (mac.v internal)                |
| feature/pool value | 16-bit signed | saturating ReLU output          |
| dense weight       | 8-bit signed  |                                 |
| dense bias         | 16-bit signed |                                 |
| dense accumulator  | 32-bit signed | (dense_engine.v internal)       |

These are all module parameters and can be resized for a different
network shape (image size, filter count, kernel size, dense width) by
changing the parameters passed into `top.v` / `controller.v` and
regenerating matching `.mem` files.
