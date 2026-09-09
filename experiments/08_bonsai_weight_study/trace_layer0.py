"""Dump layer-0 intermediates (float32) from the mlx-lm Bonsai model for Rust parity debugging."""
import json, sys
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.models.gated_delta import gated_delta_update

model_dir, out_dir, ids = sys.argv[1], sys.argv[2], [int(t) for t in sys.argv[3].split(",")]
model, _ = load(model_dir)
model.set_dtype(mx.float32)
lm = model.language_model
text = lm.model
layer = text.layers[0]
la = layer.linear_attn
h = text.embed_tokens(mx.array([ids]))
B, S, _ = h.shape
shapes = {}
def dump(name, arr):
    a = np.array(arr.astype(mx.float32)).reshape(S, -1)
    a.astype("<f4").tofile(f"{out_dir}/trace_{name}.f32"); shapes[name] = list(a.shape)
x_norm = layer.input_layernorm(h); dump("x_norm", x_norm)
qkv = la.in_proj_qkv(x_norm); dump("qkv", qkv)
z = la.in_proj_z(x_norm); dump("z", z)
b = la.in_proj_b(x_norm); a = la.in_proj_a(x_norm); dump("b", b); dump("a", a)
conv_in = mx.concatenate([mx.zeros((B, la.conv_kernel_size - 1, la.conv_dim), dtype=h.dtype), qkv], axis=1)
conv_out = nn.silu(la.conv1d(conv_in)); dump("conv_out", conv_out)
q, k, v = [t.reshape(B, S, hh, d) for t, hh, d in zip(mx.split(conv_out, [la.key_dim, 2 * la.key_dim], -1), [la.num_k_heads, la.num_k_heads, la.num_v_heads], [la.head_k_dim, la.head_k_dim, la.head_v_dim])]
inv_scale = k.shape[-1] ** -0.5
qn = (inv_scale ** 2) * mx.fast.rms_norm(q, None, 1e-6); kn = inv_scale * mx.fast.rms_norm(k, None, 1e-6)
dump("qn", qn); dump("kn", kn)
core, state = gated_delta_update(qn, kn, v, a, b, la.A_log, la.dt_bias, None, None, use_kernel=True)
dump("core", core)
core_ops, _ = gated_delta_update(qn, kn, v, a, b, la.A_log, la.dt_bias, None, None, use_kernel=False)
dump("core_ops", core_ops)
gated = la.norm(core, z.reshape(B, S, la.num_v_heads, la.head_v_dim)); dump("gated", gated)
mix_out = la.out_proj(gated.reshape(B, S, -1)); dump("mix_out", mix_out)
h_mid = h + mix_out; dump("h_mid", h_mid)
mlp_out = layer.mlp(layer.post_attention_layernorm(h_mid)); dump("mlp_out", mlp_out)
dump("h_out", h_mid + mlp_out)
json.dump(shapes, open(f"{out_dir}/trace_shapes.json", "w")); print(shapes)
