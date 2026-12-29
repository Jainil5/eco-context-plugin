"""SweRankEmbed-Small as an ONNX file, without PyTorch.

  python scripts/port_swerank.py nomic=<dir: model.onnx, model.safetensors> swerank=<dir: model.safetensors> out=<file.onnx>

Both models are the same network (12-layer nomic_bert), so every tensor of nomic's official ONNX file is found by value
in nomic's own checkpoint and replaced by SweRankEmbed's tensor of the same name. Fails unless every tensor of the
checkpoint is used exactly once, so a wrong mapping cannot pass. Needs `onnx`, `safetensors`.
"""
import json
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper


def read(path: str) -> dict[str, np.ndarray]:
    raw = open(path, "rb").read()
    n = struct.unpack("<Q", raw[:8])[0]
    out = {}
    for k, v in json.loads(raw[8:8 + n]).items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        buf = raw[8 + n + a:8 + n + b]
        if v["dtype"] == "BF16":
            x = (np.frombuffer(buf, "<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            x = np.frombuffer(buf, {"F32": "<f4", "F16": "<f2", "I64": "<i8"}[v["dtype"]])
        out[k] = x.reshape(v["shape"]).astype(np.float32)
    return out


args = dict(a.split("=", 1) for a in sys.argv[1:])
old, new = read(args["nomic"] + "/model.safetensors"), read(args["swerank"] + "/model.safetensors")
strip = lambda k: k.removeprefix("model.").removeprefix("new.").removeprefix("bert.")  # noqa: E731
old, new = {strip(k): v for k, v in old.items()}, {strip(k): v for k, v in new.items()}
print("only in nomic", sorted(set(old) - set(new)), "only in swerank", sorted(set(new) - set(old)))
g, used = onnx.load(args["nomic"] + "/model.onnx"), set()
for init in g.graph.initializer:
    x = numpy_helper.to_array(init)
    if x.dtype != np.float32 or x.size < 700:
        continue
    for k, v in old.items():
        if k in used or v.size != x.size:
            continue
        for t in (False, True):
            w = v.T if t else v
            if w.shape == x.shape and np.array_equal(w, x):
                init.CopyFrom(numpy_helper.from_array((new[k].T if t else new[k]).copy(), init.name))
                used.add(k)
                break
        else:
            continue
        break
    else:
        raise SystemExit(f"no match for {init.name} {x.shape}")
assert used == set(old), sorted(set(old) - used)
onnx.save(g, args["out"])
print("replaced", len(used), "tensors")
