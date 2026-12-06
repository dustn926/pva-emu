"""Print Transpose perms / Reshape targets / broadcast Adds with input shapes for an ONNX model."""
import sys
from collections import Counter

import onnx
from onnx import numpy_helper, shape_inference

m = shape_inference.infer_shapes(onnx.load(sys.argv[1]))
shp = {}
for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
    shp[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
for i in m.graph.initializer:
    shp[i.name] = list(i.dims)
const = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}

seen = Counter()
for n in m.graph.node:
    if n.op_type == "Transpose":
        perm = next(list(a.ints) for a in n.attribute if a.name == "perm")
        seen[f"Transpose {shp.get(n.input[0])} perm={perm}"] += 1
    elif n.op_type == "Reshape":
        seen[f"Reshape {shp.get(n.input[0])} -> {shp.get(n.output[0])}"] += 1
    elif n.op_type in ("Add", "Mul", "Div") and shp.get(n.input[0]) != shp.get(n.input[1]):
        seen[f"{n.op_type} {shp.get(n.input[0])} x {shp.get(n.input[1])}"] += 1
    elif n.op_type in ("MatMul", "Softmax", "LayerNormalization", "Split", "Slice", "Squeeze", "Unsqueeze"):
        seen[f"{n.op_type} {[shp.get(i) for i in n.input[:2]]}"] += 1
for k, v in sorted(seen.items()):
    print(f"{v:4d}  {k}")
