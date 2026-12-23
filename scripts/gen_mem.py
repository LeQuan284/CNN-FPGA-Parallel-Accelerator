#!/usr/bin/env python3
"""
gen_mem.py - Export a model trained by the companion training script
(Input(28,28,1) -> Conv2D(4,3x3,no activation) -> ReLU -> MaxPooling2D(2x2)
 -> Flatten -> Dense(10,no activation), saved as digit_model.keras /
 digit_model_final.keras) into the .mem files this RTL project reads via
$readmemh.

--------------------------------------------------------------------------
WHY THIS IS MORE THAN A STRAIGHT WEIGHT DUMP
--------------------------------------------------------------------------
1) Training normalizes pixels to [0,1] (`x = x/255.0`), but the hardware's
   image_rom feeds the MAC RAW 8-bit pixels (0..255) - there is no divider
   in hardware. Since 255*pixel_float == pixel_int, this is equivalent to
   an extra x255 gain that must be folded into the quantization scale,
   otherwise every conv accumulator would be ~255x too large relative to
   what the trained weights expect, and biases would be added at the
   wrong scale entirely. This script derives that combined scale
   (`feature_scale = conv_weight_scale * 255`) and uses it consistently
   for both the conv bias and (chained) the dense bias.

2) Keras' Flatten() on a (H,W,C) tensor flattens as h*(W*C)+w*C+c, but
   this hardware's pool_ram (and therefore dense_weight_rom) is addressed
   channel-first: c*(H*W)+h*W+w. The Dense layer's weight ROWS are
   reordered to match before quantization.

3) Weights are quantized to int8 / biases to int16 (matching the RTL's
   ROM widths). A short calibration pass (using the actual Keras layers,
   so it's numerically exact, not hand-rolled conv math) measures the
   real pre-ReLU activation range on real MNIST images and rescales the
   conv weight quantization step so the 16-bit feature_ram doesn't
   saturate on most inputs.

4) After quantization, this script runs a fully-vectorized NumPy replica
   of the hardware's INTEGER datapath (same saturating ReLU, same
   maxpool, same flatten order) over the MNIST test set and reports
   accuracy + agreement with the float model - i.e. you get a "would this
   pass on the FPGA" accuracy number before ever touching Verilog.

--------------------------------------------------------------------------
USAGE
--------------------------------------------------------------------------
    python3 gen_mem.py \
        --model digit_model.keras \
        --out ../mem \
        --test_index 0

Requires: tensorflow (only to load the .keras file and MNIST; the actual
quantization/inference replica below is pure NumPy).
"""
import argparse
import os
import numpy as np

# ---------------------------------------------------------------------------
# Fixed architecture constants (must match rtl/controller.v parameters)
# ---------------------------------------------------------------------------
IMG_DIM     = 28
KDIM        = 3
NUM_FILTERS = 4
CONV_DIM    = IMG_DIM - KDIM + 1       # 26
POOL_DIM    = CONV_DIM // 2            # 13
FLAT_COUNT  = NUM_FILTERS * POOL_DIM * POOL_DIM  # 676
NUM_CLASSES = 10

CONV_W_BITS  = 8
CONV_B_BITS  = 16
FEAT_BITS    = 16     # feature_ram / pool_ram width (saturating ReLU output)
DENSE_W_BITS = 8
DENSE_B_BITS = 16


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def sym_scale_for_int8(x, bits=CONV_W_BITS):
    """Symmetric per-tensor scale that maps max(|x|) to the largest
    representable magnitude of a signed `bits`-bit integer."""
    maxabs = float(np.max(np.abs(x)))
    qmax = (1 << (bits - 1)) - 1
    return (qmax / maxabs) if maxabs > 0 else 1.0


def quantize(x, scale, bits):
    qmax = (1 << (bits - 1)) - 1
    qmin = -(1 << (bits - 1))
    return np.clip(np.round(np.asarray(x, dtype=np.float64) * scale), qmin, qmax).astype(np.int64)


def to_hex(val, bits):
    mask = (1 << bits) - 1
    return format(int(val) & mask, 'x').rjust(bits // 4, '0')


def write_mem(path, values, bits):
    with open(path, "w") as fp:
        for v in values:
            fp.write(to_hex(v, bits) + "\n")
    print(f"  wrote {path}  ({len(values)} x {bits}-bit words)")


def reorder_flatten_keras_to_hw(dense_kernel):
    """Keras Flatten() order (h*W*C+w*C+c) -> hardware channel-first order
    (c*H*W+h*W+w). dense_kernel: (FLAT_COUNT, NUM_CLASSES)."""
    H, W, C = POOL_DIM, POOL_DIM, NUM_FILTERS
    assert dense_kernel.shape[0] == H * W * C
    out = np.zeros_like(dense_kernel)
    k = np.arange(H * W * C)
    c = k % C
    w = (k // C) % W
    h = k // (W * C)
    k_hw = c * (H * W) + h * W + w
    out[k_hw, :] = dense_kernel[k, :]
    return out


# ---------------------------------------------------------------------------
# Vectorized NumPy replica of the hardware's INTEGER datapath (for
# pre-FPGA accuracy validation).
# ---------------------------------------------------------------------------
def sat_relu_np(x, bits):
    maxv = (1 << (bits - 1)) - 1
    return np.clip(x, 0, maxv)


def hw_infer_batch(images_u8, conv_w_i, conv_b_i, dense_w_i, dense_b_i):
    """
    images_u8   : (N,28,28) uint8, RAW pixels (0..255) - exactly what
                  image_rom would be loaded with.
    conv_w_i    : (4,3,3) int   - already-quantized conv weights
    conv_b_i    : (4,)   int    - already-quantized conv biases
    dense_w_i   : (676,10) int  - already-quantized, HARDWARE row order
    dense_b_i   : (10,) int
    Returns (pred_digit (N,), dense_out (N,10)) using the SAME integer
    arithmetic and saturating ReLU as the RTL.
    """
    x = images_u8.astype(np.int64)
    N = x.shape[0]
    patches = np.lib.stride_tricks.sliding_window_view(x, (KDIM, KDIM), axis=(1, 2))
    # patches: (N, 26, 26, 3, 3)
    conv = np.tensordot(patches, conv_w_i, axes=([3, 4], [1, 2]))   # (N,26,26,4)
    conv = conv + conv_b_i.reshape(1, 1, 1, NUM_FILTERS)
    conv = np.transpose(conv, (0, 3, 1, 2))                        # (N,4,26,26)
    feature = sat_relu_np(conv, FEAT_BITS)

    fN = feature.reshape(N, NUM_FILTERS, POOL_DIM, 2, POOL_DIM, 2)
    pool = fN.max(axis=(3, 5))                                     # (N,4,13,13)
    flat = pool.reshape(N, FLAT_COUNT)                             # hw channel-first order

    dense_out = flat.astype(np.int64) @ dense_w_i.astype(np.int64) + dense_b_i.reshape(1, -1)
    pred = np.argmax(dense_out, axis=1)
    return pred, dense_out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="digit_model.keras",
                    help="Path to the trained .keras/.h5 model")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mem"),
                    help="Output directory for .mem files")
    ap.add_argument("--calib_samples", type=int, default=500,
                    help="Number of MNIST test images used to calibrate the conv scale")
    ap.add_argument("--saturation_target", type=float, default=0.9,
                    help="Target fraction of the int16 feature range to use before clipping")
    ap.add_argument("--test_index", type=int, default=0,
                    help="MNIST test-set index to export as image.mem (-1 to skip)")
    ap.add_argument("--eval_samples", type=int, default=2000,
                    help="Number of test images used for the post-quantization accuracy report")
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow.keras.datasets import mnist

    print(f"Loading model: {args.model}")
    model = tf.keras.models.load_model(args.model)

    conv_layer = None
    dense_layer = None
    for layer in model.layers:
        cls = layer.__class__.__name__
        if cls == "Conv2D" and conv_layer is None:
            conv_layer = layer
        if cls == "Dense":
            dense_layer = layer  # last Dense wins -> final logits layer
    if conv_layer is None or dense_layer is None:
        raise RuntimeError("Model must contain a Conv2D layer and a Dense layer")

    conv_kernel, conv_bias = conv_layer.get_weights()      # (3,3,1,4), (4,)
    dense_kernel, dense_bias = dense_layer.get_weights()   # (676,10), (10,)

    conv_kernel = np.squeeze(conv_kernel, axis=2)          # (3,3,4)
    conv_kernel_hw = np.transpose(conv_kernel, (2, 0, 1))  # (4,3,3) = (f,kr,kc)
    dense_kernel_hw = reorder_flatten_keras_to_hw(dense_kernel)  # (676,10)

    # ------------------------------------------------------------------
    print("Loading MNIST test set for calibration/validation...")
    (_, _), (x_test, y_test) = mnist.load_data()   # x_test: (N,28,28) uint8, RAW 0..255

    # ------------------------------------------------------------------
    # 1) Initial symmetric int8 scale for conv weights
    # ------------------------------------------------------------------
    cw_scale0 = sym_scale_for_int8(conv_kernel_hw, CONV_W_BITS)

    # ------------------------------------------------------------------
    # 2) Calibrate against REAL pre-ReLU activations (exact, via the
    #    actual Keras layers) to avoid saturating the 16-bit feature_ram.
    #    Training normalizes with x/255.0, so we replicate that here to
    #    get the true float activation distribution the model expects.
    # ------------------------------------------------------------------
    n_calib = min(args.calib_samples, x_test.shape[0])
    x_calib = (x_test[:n_calib].astype(np.float32) / 255.0)[..., np.newaxis]
    conv_out_float = conv_layer(x_calib).numpy()   # (N,26,26,4) pre-ReLU, post-bias

    max_abs_preact = float(np.max(np.abs(conv_out_float)))
    feature_scale0 = cw_scale0 * 255.0             # accounts for raw-pixel x255 gain
    predicted_max = feature_scale0 * max_abs_preact
    target_max = args.saturation_target * ((1 << (FEAT_BITS - 1)) - 1)

    if predicted_max > target_max:
        adjust = target_max / predicted_max
        cw_scale = cw_scale0 * adjust
        print(f"Rescaling conv weight quantization to avoid feature_ram saturation "
              f"(x{adjust:.4f})")
    else:
        cw_scale = cw_scale0

    feature_scale = cw_scale * 255.0

    # ------------------------------------------------------------------
    # 3) Quantize conv weights/bias with the final scale
    # ------------------------------------------------------------------
    conv_w_i = quantize(conv_kernel_hw, cw_scale, CONV_W_BITS)
    conv_b_i = quantize(conv_bias, feature_scale, CONV_B_BITS)

    # ------------------------------------------------------------------
    # 4) Quantize dense weights/bias (chained scale = feature_scale * dw_scale)
    # ------------------------------------------------------------------
    dw_scale = sym_scale_for_int8(dense_kernel_hw, DENSE_W_BITS)
    dense_w_i = quantize(dense_kernel_hw, dw_scale, DENSE_W_BITS)
    dense_b_i = quantize(dense_bias, feature_scale * dw_scale, DENSE_B_BITS)

    print(f"\nconv_weight_scale = {cw_scale:.6f}   (255x pixel-gain -> feature_scale = {feature_scale:.4f})")
    print(f"dense_weight_scale = {dw_scale:.6f}")
    print(f"max |pre-ReLU conv activation| over {n_calib} calib images = {max_abs_preact:.4f}")
    print(f"predicted max feature_ram magnitude before this rescale = {predicted_max:.1f} "
          f"(int16 max = {(1<<(FEAT_BITS-1))-1})")

    # ------------------------------------------------------------------
    # 5) Write .mem files
    # ------------------------------------------------------------------
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\nWriting .mem files to {out_dir}")
    write_mem(os.path.join(out_dir, "conv_weights.mem"), conv_w_i.reshape(-1).tolist(), CONV_W_BITS)
    write_mem(os.path.join(out_dir, "conv_bias.mem"), conv_b_i.reshape(-1).tolist(), CONV_B_BITS)
    # dense_weight_rom address = neuron_idx*FLAT_COUNT + k -> row-major (neuron, k)
    write_mem(os.path.join(out_dir, "dense_weights.mem"),
              dense_w_i.transpose(1, 0).reshape(-1).tolist(), DENSE_W_BITS)
    write_mem(os.path.join(out_dir, "dense_bias.mem"), dense_b_i.reshape(-1).tolist(), DENSE_B_BITS)

    if 0 <= args.test_index < x_test.shape[0]:
        img = x_test[args.test_index]   # RAW uint8 0..255 - matches image_rom directly
        write_mem(os.path.join(out_dir, "image.mem"), img.reshape(-1).tolist(), 8)
        pred_i, _ = hw_infer_batch(img[np.newaxis, ...], conv_w_i, conv_b_i, dense_w_i, dense_b_i)
        with open(os.path.join(out_dir, "expected.txt"), "w") as fp:
            fp.write(str(int(pred_i[0])) + "\n")
        print(f"Wrote image.mem + expected.txt for MNIST test image #{args.test_index} "
              f"(true label = {int(y_test[args.test_index])})")
        print("  -> run ./sim.sh to check this real image on the RTL")

    # ------------------------------------------------------------------
    # 6) Post-quantization accuracy report (int datapath replica vs float
    #    model vs ground truth), so you know what to expect before
    #    touching the FPGA.
    # ------------------------------------------------------------------
    n_eval = min(args.eval_samples, x_test.shape[0])
    x_eval_u8 = x_test[:n_eval]
    y_eval = y_test[:n_eval]

    hw_pred, _ = hw_infer_batch(x_eval_u8, conv_w_i, conv_b_i, dense_w_i, dense_b_i)

    float_logits = model.predict((x_eval_u8.astype(np.float32) / 255.0)[..., np.newaxis], verbose=0)
    float_pred = np.argmax(float_logits, axis=1)

    hw_acc = float(np.mean(hw_pred == y_eval))
    float_acc = float(np.mean(float_pred == y_eval))
    agree = float(np.mean(hw_pred == float_pred))

    print(f"\n== Post-quantization validation over {n_eval} test images ==")
    print(f"Float model accuracy            : {float_acc*100:.2f}%")
    print(f"Quantized (hw-integer) accuracy  : {hw_acc*100:.2f}%")
    print(f"Agreement between float and quantized predictions: {agree*100:.2f}%")


if __name__ == "__main__":
    main()
