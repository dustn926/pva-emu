"""Vision encoder (Swin-T) on the PVA via PVA Solutions DLInference: input prep and output check.

  python3 vision.py prep swin_t     -> swin_t_in_s8.bin  (HWC int8, the processed model's input scale)
  python3 vision.py cmp  swin_t     -> PVA logits (swin_t_out_pva.bin) vs ORT FP32 / ORT INT8 QDQ

Files: swin_t_Opset18.onnx (FP32, ONNX model zoo = torchvision swin_t IMAGENET1K_V1), swin_t_processed.onnx
(PVA Solutions quantize_model.py: modelopt INT8 QDQ calibrated on daisy.jpg, first QuantizeLinear removed),
daisy.jpg. Preprocessing = quantize_model.py's imagenet_normalize (resize 224x224, ImageNet mean/std).
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

FP32 = {"swin_t": "swin_t_Opset18.onnx"}


def imagenet_normalize(path, h=224, w=224):  # same as pva-solutions samples/assets/onnx/quantize_model.py
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = Image.open(path).convert("RGB").resize((w, h))
    return (np.float32(img) / 255 - mean) / std  # HWC


def input_scale(q):
    inp = q.graph.input[0].name
    dq = next(n for n in q.graph.node if n.op_type == "DequantizeLinear" and n.input[0] == inp)
    init = next(i for i in q.graph.initializer if i.name == dq.input[1])
    return inp, float(onnx.numpy_helper.to_array(init).flat[0])


mode, name = sys.argv[1], sys.argv[2]
img = sys.argv[3] if len(sys.argv) > 3 else "daisy.jpg"
q = onnx.load(f"{name}_processed.onnx")
inp, scale = input_scale(q)
hwc = imagenet_normalize(img)
xq = np.clip(np.round(hwc / scale), -128, 127).astype(np.int8)

if mode == "prep":
    xq.tofile(f"{name}_in_s8.bin")
    print(f"scale={scale}, wrote {name}_in_s8.bin HWC={xq.shape}")
    sys.exit()

chw = hwc.transpose(2, 0, 1)[None]
s32 = ort.InferenceSession(FP32[name])
fp32 = s32.run(None, {s32.get_inputs()[0].name: chw})[0].ravel()
qin = ort.InferenceSession(f"{name}_processed.onnx").get_inputs()[0]
xin = xq if len(qin.shape) == 3 else xq.transpose(2, 0, 1)[None]  # processed input layout as stored in the model
fq = ort.InferenceSession(f"{name}_processed.onnx").run(None, {inp: xin})[0].ravel()
pva = np.fromfile(f"{name}_out_pva.bin", np.float32)


def report(lbl, a, b):
    cos = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    ta, tb = np.argsort(-a)[:5], np.argsort(-b)[:5]
    print(f"{lbl:26s}: cos={cos:.5f}  top1 {ta[0]} vs {tb[0]} ({'same' if ta[0] == tb[0] else 'DIFF'})"
          f"  top5 overlap {len(set(ta) & set(tb))}/5")


print(f"{name} on {img}: FP32 top5 {np.argsort(-fp32)[:5].tolist()}, PVA top5 {np.argsort(-pva)[:5].tolist()}")
report("ORT INT8 (QDQ) vs FP32", fq, fp32)
report("PVA vs FP32", pva, fp32)
report("PVA vs ORT INT8", pva, fq)
