"""Dump per-layer reference activations from the ternary Bonsai pack via mlx-lm.

usage: python dump_oracle.py MODEL_DIR OUT_DIR token_id,token_id,... [n_layers]
Writes OUT_DIR/{embed,layer_NN,final_norm,logits}.f32 (row-major float32) + shapes.json.
"""
import json, sys
import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask

model_dir, out_dir, ids = sys.argv[1], sys.argv[2], [int(t) for t in sys.argv[3].split(",")]
n_layers = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] != "--f32" else None
model, tok = load(model_dir)
if "--f32" in sys.argv:
    import mlx.nn as nn
    model.set_dtype(mx.float32)
    sys.argv.remove("--f32")
lm = model.language_model if hasattr(model, "language_model") else model.model
text = lm.model if hasattr(lm, "model") else lm
layers = text.layers if n_layers is None else text.layers[:n_layers]
x = mx.array([ids])
h = text.embed_tokens(x)
shapes = {}
def dump(name, arr):
    a = np.array(arr.astype(mx.float32))[0]
    a.astype("<f4").tofile(f"{out_dir}/{name}.f32"); shapes[name] = list(a.shape)
dump("embed", h)
attn_mask = create_attention_mask(h, None)
for i, layer in enumerate(layers):
    # Calling layers directly bypasses the model-level mask: full-attention
    # layers need the causal mask, GDN layers take None (no padding).
    h = layer(h, None if layer.is_linear else attn_mask, None)
    dump(f"layer_{i:02d}", h)
if n_layers is None:
    hn = text.norm(h); dump("final_norm", hn)
    logits = lm.lm_head(hn) if hasattr(lm, "lm_head") else model.lm_head(hn)
    dump("logits", logits)
    top = np.argsort(-np.array(logits.astype(mx.float32))[0, -1])[:5].tolist()
    shapes["top5_last"] = top
json.dump(shapes, open(f"{out_dir}/shapes.json", "w"))
print(shapes)
