"""Aggregate bonsai_weight_study CSVs into markdown tables (per tensor kind, per layer)."""
import csv, sys, statistics as st
from collections import defaultdict

def load(path):
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        h = [int(x) for x in r["code_hist"].split(";")]
        tot = sum(h)
        r["_hist"] = [x / tot for x in h]
        for k, v in list(r.items()):
            if k in ("name", "kind", "layer", "code_hist") or k.startswith(("_", "mag_bin")):
                continue
            r[k] = float(v) if v not in ("", "nan", "NaN") else None
    return rows

def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.fmean(xs) if xs else None

def fmt(x, p=3):
    return "-" if x is None else f"{x:.{p}f}"

def table(rows, cols, key):
    groups = defaultdict(list)
    for r in rows:
        groups[key(r)].append(r)
    print("| " + " | ".join(["group", "n"] + cols) + " |")
    print("|" + "---|" * (len(cols) + 2))
    for g in sorted(groups, key=lambda k: (str(type(k)), k)):
        rs = groups[g]
        vals = [fmt(mean([r[c] for r in rs]), 4 if c.startswith(("sign", "naive", "rel_err")) else 3) for c in cols]
        print("| " + " | ".join([str(g), str(len(rs))] + vals) + " |")
    print()

path = sys.argv[1]
rows = load(path)
has_base = any(r["corr_s_absmean"] is not None for r in rows)
ternary = len(rows[0]["_hist"]) > 2
for r in rows:
    r["code_zero"] = r["_hist"][1] if ternary else None
    r["code_pos"] = r["_hist"][-1]
    r["code_top"] = r["_hist"][3] if ternary else None

print(f"## {path}\n\nrows={len(rows)} ternary={ternary} base_stats={has_base}\n")
fmt_cols = ["symmetric_frac", "code_pos", "s_mean", "s_cv", "between_row_var_frac", "row_cv_mean", "colgroup_cv_mean"]
if ternary:
    fmt_cols[1:2] = ["code_zero", "code_top"]
print("### By tensor kind (mean over layers)\n")
table(rows, fmt_cols, lambda r: r["kind"])
if has_base:
    base_cols = ["corr_s_absmean", "ratio_absmean_med", "ratio_rms_med", "ratio_ls_med", "ratio_ls_iqr", "sign_agree", "sign_agree_large", "zero_frac", "naive_agree", "rel_err_bonsai", "rel_err_naive", "rel_err_naive_row", "rel_err_naive_tensor"]
    print("### Base comparison by tensor kind\n")
    table([r for r in rows if r["corr_s_absmean"] is not None], base_cols, lambda r: r["kind"])
    print("### Base comparison by layer\n")
    table([r for r in rows if r["corr_s_absmean"] is not None and r["layer"]], ["sign_agree", "zero_frac", "ratio_absmean_med", "ratio_ls_med", "rel_err_bonsai", "rel_err_naive"], lambda r: int(r["layer"]))
def bins_table(title, rs):
    edges = ["<0.25", "<0.5", "<0.75", "<1", "<1.5", "<2", ">=2"]
    acc = [[0, 0, 0] for _ in edges]
    for r in rs:
        if not r.get("mag_bin_count"):
            continue
        for i, (n, f, z) in enumerate(zip(*(map(int, r[k].split(";")) for k in ("mag_bin_count", "mag_bin_flip", "mag_bin_zero")))):
            acc[i][0] += n; acc[i][1] += f; acc[i][2] += z
    tot = sum(a[0] for a in acc)
    if not tot:
        return
    print(f"### {title}\n")
    print("| base |w|/absmean | share of weights | sign-flip rate (non-zero codes) | zero-code rate |")
    print("|---|---|---|---|")
    for e, (n, f, z) in zip(edges, acc):
        print(f"| {e} | {n/tot:.3f} | {f/max(n-z,1):.4f} | {z/max(n,1):.4f} |")
    print()

if has_base and rows[0].get("mag_bin_count"):
    bins_table("Sign flips / zeros vs base magnitude: layer tensors (pooled)", [r for r in rows if r["layer"]])
    bins_table("Sign flips / zeros vs base magnitude: embed_tokens + lm_head (pooled)", [r for r in rows if not r["layer"]])
has_cross = any(r.get("x_sign_agree") is not None for r in rows)
if has_cross:
    xc = ["x_sign_agree", "x_zero_frac", "x_zero_other_pos", "x_corr_s", "x_ratio_s_med"]
    xr = [r for r in rows if r.get("x_sign_agree") is not None]
    print("### Cross-pack (this pack vs --other) by tensor kind\n")
    table(xr, xc, lambda r: r["kind"])
    lx = [r for r in xr if r["layer"]]
    if len({r["layer"] for r in lx}) > 8:
        print("### Cross-pack by depth (layer buckets of 8)\n")
        table(lx, xc, lambda r: int(r["layer"]) // 8 * 8)
    elif lx:
        print("### Cross-pack by layer\n")
        table(lx, xc, lambda r: int(r["layer"]))
layered = [r for r in rows if r["layer"]]
if len({r["layer"] for r in layered}) > 8:
    print("### Depth trend (layer buckets of 8, all kinds)\n")
    table(layered, ["s_mean", "s_cv", "between_row_var_frac"] + (["code_zero"] if ternary else []), lambda r: int(r["layer"]) // 8 * 8)
