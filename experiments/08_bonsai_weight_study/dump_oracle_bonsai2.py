"""Dump per-layer f32 reference activations from a Bonsai 2 (Hadamard) MLX pack.

usage: python dump_oracle_bonsai2.py PACK_DIR OUT_DIR token_id,token_id,...
Same output layout as dump_oracle.py ({embed,layer_NN,final_norm,logits}.f32 + shapes.json).
Uses the pack's bundled runtime/ (stock mlx + mlx-vlm); the language model runs in float32.
"""
import json, os, sys
import mlx.core as mx
import numpy as np

pack, out_dir, ids = sys.argv[1], sys.argv[2], [int(t) for t in sys.argv[3].split(",")]
sys.path.insert(0, os.path.join(pack, "runtime"))
from vision_artifact import load_vl_model
from runtime import Packed

model, _, _ = load_vl_model(pack, load_processor=False)
lm = model.language_model
lm.set_dtype(mx.float32)
for _, m in lm.named_modules():
    if isinstance(m, Packed):
        m.dtype = mx.float32  # embedding output dtype; matmul follows the f32 input
text = lm.model
os.makedirs(out_dir, exist_ok=True)
shapes = {}


def dump(name, arr):
    a = np.array(arr.astype(mx.float32))[0]
    a.astype("<f4").tofile(f"{out_dir}/{name}.f32")
    shapes[name] = list(a.shape)


class Rec:
    """Transparent layer wrapper that records the layer's output."""

    def __init__(self, layer, i):
        self.__dict__["layer"], self.__dict__["i"] = layer, i

    def __call__(self, *a, **k):
        out = self.layer(*a, **k)
        mx.eval(out)
        dump(f"layer_{self.i:02d}", out)
        return out

    def __getattr__(self, name):
        return getattr(self.__dict__["layer"], name)


x = mx.array([ids])
dump("embed", text.embed_tokens(x))
text.layers = [Rec(l, i) for i, l in enumerate(text.layers)]
hn = text(x, cache=lm.make_cache())  # returns norm(h); layers recorded above
dump("final_norm", hn)
logits = lm.lm_head(hn)
dump("logits", logits)
shapes["top5_last"] = np.argsort(-np.array(logits.astype(mx.float32))[0, -1])[:5].tolist()
json.dump(shapes, open(f"{out_dir}/shapes.json", "w"))
print({k: v for k, v in shapes.items() if not k.startswith("layer_")}, "layers", sum(k.startswith("layer_") for k in shapes))
