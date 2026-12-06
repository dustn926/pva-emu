"""INT8-quantize a tensor-input ONNX model the same way pva-solutions' quantize_model.py does,
but with a .npy calibration set instead of an image.  Usage:
  python3 quantize_dit.py model.onnx calib.npy out_processed.onnx
Writes out_processed.onnx (first QuantizeLinear removed -> int8 input) and prints the input scale.
"""
import os
import sys
import tempfile

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import onnx
import onnx_graphsurgeon as gs
import onnxruntime as ort
from modelopt.onnx.quantization.calib_utils import CalibrationDataProvider
from modelopt.onnx.quantization.int8 import quantize as quantize_int8
from onnxsim import simplify

ort.set_default_logger_severity(4)
src, calib_path, dst = sys.argv[1:4]
tempfile.tempdir = tempfile.mkdtemp(prefix="qdit.")

model = onnx.load(src)
simp, ok = simplify(model)
assert ok
simp_path = dst.replace("_processed.onnx", ".simplified.onnx")
onnx.save(simp, simp_path)

calib = np.load(calib_path).astype(np.float32)
provider = CalibrationDataProvider(simp_path, calib)
q = quantize_int8(onnx_path=simp_path, calibration_data_reader=provider, output_path=dst,
                  use_external_data_format=False, nodes_to_quantize=[], nodes_to_exclude=[])
q.ir_version = 10
del q.graph.value_info[:]
q = onnx.shape_inference.infer_shapes(q)

# drop the first QuantizeLinear so the network takes int8 input (as the PVA samples do)
inp = simp.graph.input[0].name
qn = next((n for n in q.graph.node if n.op_type == "QuantizeLinear" and n.input[0] == inp), None)
if qn is None:  # input does not feed a quantizable op directly (e.g. Slice/Transpose first): keep fp32 input
    onnx.save(q, dst)
    print(f"saved {dst}; input stays FP32 (no QuantizeLinear on the graph input)")
    sys.exit(0)
scale = float(onnx.numpy_helper.to_array(next(i for i in q.graph.initializer if i.name == qn.input[1])).flat[0])
g = gs.import_onnx(q)
g.inputs = [g.tensors()[qn.output[0]]]
g.cleanup().toposort()
q = gs.export_onnx(gs.Graph(g.nodes, inputs=g.inputs, outputs=g.outputs, opset=20))
q.ir_version = 10
onnx.save(q, dst)
print(f"saved {dst}; input scale = {scale!r}")
from collections import Counter
print(Counter(n.op_type for n in q.graph.node))
