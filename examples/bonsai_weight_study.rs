//! Bonsai weight-format study: decode an MLX-quantized Bonsai pack and
//! measure how its codes and group scales relate to each other and, when a
//! base checkpoint is supplied, to the pretrained Qwen3.6-27B weights.
//!
//!   cargo run --release --example bonsai_weight_study -- PACK_DIR \
//!       [--base BASE_DIR] [--layers 0,1,3] [--all] [--csv out.csv]
//!
//! Without `--layers`/`--all`, layers 0,1,3 plus embed/lm_head are analysed.
//! Base tensors are looked up through BASE_DIR/model.safetensors.index.json
//! and skipped when their shard is absent.

use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use ndarray::Array2;
use sds_quantization::mlx_quant::{
    load_quantized, quantized_tensor_names, MlxQuantConfig, MlxQuantTensor,
};
use sds_quantization::safetensors::{read_header_pub, SafetensorsLoader};

struct Args {
    pack: PathBuf,
    base: Option<PathBuf>,
    layers: Option<Vec<usize>>,
    all: bool,
    csv: Option<PathBuf>,
    /// Second Bonsai pack (e.g. ternary when `pack` is 1-bit) for code-level comparison.
    other: Option<PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let pack = PathBuf::from(it.next().ok_or(
        "usage: bonsai_weight_study PACK_DIR [--base DIR] [--layers a,b] [--all] [--csv FILE]",
    )?);
    let mut a = Args {
        pack,
        base: None,
        layers: None,
        all: false,
        csv: None,
        other: None,
    };
    while let Some(flag) = it.next() {
        match flag.as_str() {
            "--base" => a.base = Some(PathBuf::from(it.next().ok_or("--base needs a path")?)),
            "--layers" => {
                a.layers = Some(
                    it.next()
                        .ok_or("--layers needs a list")?
                        .split(',')
                        .map(|s| s.trim().parse::<usize>().map_err(|e| e.to_string()))
                        .collect::<Result<_, _>>()?,
                )
            }
            "--all" => a.all = true,
            "--csv" => a.csv = Some(PathBuf::from(it.next().ok_or("--csv needs a path")?)),
            "--other" => a.other = Some(PathBuf::from(it.next().ok_or("--other needs a path")?)),
            other => return Err(format!("unknown flag {other}")),
        }
    }
    Ok(a)
}

/// `language_model.model.layers.3.self_attn.q_proj` → (kind, Some(3)).
fn classify(name: &str) -> (String, Option<usize>) {
    let layer = name
        .split('.')
        .collect::<Vec<_>>()
        .windows(2)
        .find(|w| w[0] == "layers")
        .and_then(|w| w[1].parse().ok());
    let kind = name.rsplit('.').next().unwrap_or(name).to_string();
    (kind, layer)
}

/// Map a pack name onto the HF base checkpoint name.
fn base_name(pack: &str) -> String {
    if let Some(rest) = pack.strip_prefix("language_model.model.") {
        format!("model.language_model.{rest}.weight")
    } else if let Some(rest) = pack.strip_prefix("language_model.") {
        format!("{rest}.weight")
    } else {
        format!("{pack}.weight")
    }
}

struct BaseIndex {
    dir: PathBuf,
    map: HashMap<String, String>,
}

impl BaseIndex {
    fn open(dir: &Path) -> Result<Self, Box<dyn Error>> {
        let v: serde_json::Value = serde_json::from_str(&fs::read_to_string(
            dir.join("model.safetensors.index.json"),
        )?)?;
        let map = v["weight_map"]
            .as_object()
            .ok_or("bad index")?
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string()))
            .collect();
        Ok(Self {
            dir: dir.to_path_buf(),
            map,
        })
    }

    fn load(&self, name: &str) -> Option<Array2<f32>> {
        let shard = self.dir.join(self.map.get(name)?);
        if !shard.exists() {
            return None;
        }
        SafetensorsLoader::load_tensor_2d(&shard, name)
            .ok()
            .flatten()
    }
}

fn median_iqr(v: &mut [f32]) -> (f32, f32) {
    if v.is_empty() {
        return (f32::NAN, f32::NAN);
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
    (q(0.5), q(0.75) - q(0.25))
}

fn cv(v: &[f32]) -> f32 {
    let n = v.len() as f64;
    let mean = v.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var = v.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
    (var.sqrt() / mean) as f32
}

#[derive(Default)]
struct Row {
    name: String,
    kind: String,
    layer: Option<usize>,
    rows: usize,
    cols: usize,
    hist: Vec<u64>,
    symmetric_frac: f32,
    s_mean: f32,
    s_cv: f32,
    between_row_var_frac: f32,
    row_cv_mean: f32,
    colgroup_cv_mean: f32,
    base: Option<BaseStats>,
    cross: Option<CrossStats>,
}

/// Code-level comparison of the same matrix in two packs.
#[derive(Default)]
struct CrossStats {
    /// Sign agreement where both codes are non-zero.
    sign_agree: f32,
    /// Fraction of weights zero in either pack (0 for binary/binary).
    zero_frac: f32,
    /// Among weights that are zero in exactly one pack, the sign split of the other pack's code (fraction positive).
    zero_other_pos: f32,
    corr_s: f32,
    ratio_s_med: f32,
}

#[derive(Default)]
struct BaseStats {
    corr_s_absmean: f32,
    ratio_absmean_med: f32,
    ratio_absmean_iqr: f32,
    ratio_rms_med: f32,
    ratio_ls_med: f32,
    ratio_ls_iqr: f32,
    sign_agree: f32,
    sign_agree_large: f32,
    zero_frac: f32,
    naive_agree: f32,
    rel_err_bonsai: f32,
    rel_err_naive: f32,
    /// Per |w|/absmean bin (upper edges in `MAG_BINS`): weight count, sign
    /// flips vs. base among non-zero codes, and zero codes.
    mag_bins: Vec<(u64, u64, u64)>,
    /// Naive-recipe reconstruction error with per-row / per-tensor absmean
    /// instead of per-group (scale-granularity what-if).
    rel_err_naive_row: f32,
    rel_err_naive_tensor: f32,
}

const MAG_BINS: [f32; 7] = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, f32::INFINITY];

fn mag_bin(x: f32) -> usize {
    MAG_BINS
        .iter()
        .position(|&e| x < e)
        .unwrap_or(MAG_BINS.len() - 1)
}

/// Effective per-group magnitude `s_g` and whether the used code alphabet is
/// symmetric about zero. `max_code` is the largest code present in the tensor
/// (ternary packs use {0,1,2} of the 2-bit range).
fn group_alphabet(scale: f32, bias: f32, max_code: u8) -> (f32, bool) {
    let hi = scale * max_code as f32 + bias;
    let lo = bias;
    let s_g = lo.abs().max(hi.abs());
    let symmetric = (lo.abs() - hi.abs()).abs() <= 1e-3 * s_g.max(1e-12);
    (s_g, symmetric)
}

fn cross_compare(t: &MlxQuantTensor, o: &MlxQuantTensor, s_t: &Array2<f32>) -> Option<CrossStats> {
    if t.codes.dim() != o.codes.dim() || t.group_size != o.group_size {
        return None;
    }
    let (rows, cols) = t.codes.dim();
    let g = t.group_size;
    let groups = cols / g;
    let max_t = t.codes.iter().copied().max().unwrap_or(0);
    let max_o = o.codes.iter().copied().max().unwrap_or(0);
    let mut s_o = Array2::<f32>::zeros((rows, groups));
    for r in 0..rows {
        for gi in 0..groups {
            s_o[[r, gi]] = group_alphabet(o.scales[[r, gi]], o.biases[[r, gi]], max_o).0;
        }
    }
    let (mut agree, mut both, mut zero_any, mut one_zero, mut other_pos) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut sx, mut sy, mut sxy, mut sxx, mut syy) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let mut ratio = Vec::with_capacity(rows * groups);
    for r in 0..rows {
        for gi in 0..groups {
            let (x, y) = (s_t[[r, gi]] as f64, s_o[[r, gi]] as f64);
            sx += x;
            sy += y;
            sxy += x * y;
            sxx += x * x;
            syy += y * y;
            ratio.push((x / y.max(1e-30)) as f32);
            for c in gi * g..(gi + 1) * g {
                let tv = ((t.scales[[r, gi]] * t.codes[[r, c]] as f32 + t.biases[[r, gi]])
                    / s_t[[r, gi]].max(1e-30))
                .round() as i32;
                let ov = ((o.scales[[r, gi]] * o.codes[[r, c]] as f32 + o.biases[[r, gi]])
                    / s_o[[r, gi]].max(1e-30))
                .round() as i32;
                match (tv == 0, ov == 0) {
                    (false, false) => {
                        both += 1;
                        agree += ((tv > 0) == (ov > 0)) as u64;
                    }
                    (true, true) => zero_any += 1,
                    (tz, _) => {
                        zero_any += 1;
                        one_zero += 1;
                        other_pos += (if tz { ov > 0 } else { tv > 0 }) as u64;
                    }
                }
            }
        }
    }
    let _ = (max_t, max_o);
    let n = (rows * groups) as f64;
    let corr = (n * sxy - sx * sy) / ((n * sxx - sx * sx).sqrt() * (n * syy - sy * sy).sqrt());
    let (ratio_s_med, _) = median_iqr(&mut ratio);
    Some(CrossStats {
        sign_agree: agree as f32 / both.max(1) as f32,
        zero_frac: zero_any as f32 / (rows * cols) as f32,
        zero_other_pos: other_pos as f32 / one_zero.max(1) as f32,
        corr_s: corr as f32,
        ratio_s_med,
    })
}

fn analyse(
    name: &str,
    t: &MlxQuantTensor,
    base: Option<&Array2<f32>>,
    other: Option<&MlxQuantTensor>,
) -> Row {
    let (kind, layer) = classify(name);
    let (rows, cols) = t.codes.dim();
    let g = t.group_size;
    let groups = cols / g;
    let n_codes = 1usize << t.bits;

    let mut hist = vec![0u64; n_codes];
    for &q in t.codes.iter() {
        hist[q as usize] += 1;
    }

    // Per-group magnitude s_g (independent of the MLX scale/bias packing).
    let max_code = hist.iter().rposition(|&h| h > 0).unwrap_or(0) as u8;
    let mut s = Array2::<f32>::zeros((rows, groups));
    let mut symmetric = 0usize;
    for r in 0..rows {
        for gi in 0..groups {
            let (s_g, sym) = group_alphabet(t.scales[[r, gi]], t.biases[[r, gi]], max_code);
            s[[r, gi]] = s_g;
            symmetric += sym as usize;
        }
    }
    let s_flat: Vec<f32> = s.iter().copied().collect();
    let s_mean = s_flat.iter().sum::<f32>() / s_flat.len() as f32;
    let s_cv = cv(&s_flat);
    let total_var = {
        let m = s_mean as f64;
        s_flat.iter().map(|&x| (x as f64 - m).powi(2)).sum::<f64>() / s_flat.len() as f64
    };
    let row_means: Vec<f64> = s
        .outer_iter()
        .map(|r| r.iter().map(|&x| x as f64).sum::<f64>() / groups as f64)
        .collect();
    let between = row_means
        .iter()
        .map(|&m| (m - s_mean as f64).powi(2))
        .sum::<f64>()
        / rows as f64;
    let row_cv_mean = s
        .outer_iter()
        .map(|r| cv(r.as_slice().unwrap()))
        .sum::<f32>()
        / rows as f32;
    let colgroup_cv_mean = (0..groups)
        .map(|gi| cv(&s.column(gi).to_vec()))
        .sum::<f32>()
        / groups as f32;

    let mut row = Row {
        name: name.to_string(),
        kind,
        layer,
        rows,
        cols,
        hist,
        symmetric_frac: symmetric as f32 / (rows * groups) as f32,
        s_mean,
        s_cv,
        between_row_var_frac: (between / total_var.max(1e-30)) as f32,
        row_cv_mean,
        colgroup_cv_mean,
        base: None,
        cross: None,
    };
    row.cross = other.and_then(|o| cross_compare(t, o, &s));

    let Some(w) = base else { return row };
    if w.dim() != (rows, cols) {
        eprintln!(
            "  base shape {:?} != pack shape {:?}; skipping base stats",
            w.dim(),
            (rows, cols)
        );
        return row;
    }

    let ternary = t.bits >= 2;
    let mut ratio_absmean = Vec::with_capacity(rows * groups);
    let mut ratio_rms = Vec::with_capacity(rows * groups);
    let mut ratio_ls = Vec::with_capacity(rows * groups);
    let (mut sx, mut sy, mut sxy, mut sxx, mut syy) = (0f64, 0f64, 0f64, 0f64, 0f64);
    let (mut agree, mut agree_large, mut n_large, mut zeros, mut naive_agree) =
        (0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut err_b, mut err_n, mut norm) = (0f64, 0f64, 0f64);
    let (mut err_row, mut err_tensor) = (0f64, 0f64);
    let mut mag_bins = vec![(0u64, 0u64, 0u64); MAG_BINS.len()];
    let row_absmean: Vec<f32> = w
        .outer_iter()
        .map(|r| r.iter().map(|x| x.abs()).sum::<f32>() / cols as f32)
        .collect();
    let tensor_absmean = row_absmean.iter().sum::<f32>() / rows as f32;
    let naive_at = |wv: f32, sc: f32| -> f32 {
        if ternary {
            (wv / sc.max(1e-30)).round().clamp(-1.0, 1.0) * sc
        } else if wv >= 0.0 {
            sc
        } else {
            -sc
        }
    };
    for r in 0..rows {
        for gi in 0..groups {
            let s_g = s[[r, gi]];
            let scale = t.scales[[r, gi]];
            let bias = t.biases[[r, gi]];
            let c0 = gi * g;
            let mut absmean = 0f32;
            let mut sq = 0f32;
            for c in c0..c0 + g {
                absmean += w[[r, c]].abs();
                sq += w[[r, c]] * w[[r, c]];
            }
            absmean /= g as f32;
            let rms = (sq / g as f32).sqrt();
            // least-squares scale for the shipped codes: <w, t> / <t, t>
            let (mut wt, mut tt) = (0f32, 0f32);
            for c in c0..c0 + g {
                let tval = (scale * t.codes[[r, c]] as f32 + bias) / s_g.max(1e-30);
                wt += w[[r, c]] * tval;
                tt += tval * tval;
            }
            let s_ls = if tt > 0.0 { wt / tt } else { f32::NAN };
            ratio_absmean.push(s_g / absmean.max(1e-30));
            ratio_rms.push(s_g / rms.max(1e-30));
            ratio_ls.push(s_g / s_ls);
            let (x, y) = (s_g as f64, absmean as f64);
            sx += x;
            sy += y;
            sxy += x * y;
            sxx += x * x;
            syy += y * y;
            for c in c0..c0 + g {
                let wv = w[[r, c]];
                let deq = scale * t.codes[[r, c]] as f32 + bias;
                let tval = (deq / s_g.max(1e-30)).round() as i32;
                let naive = if ternary {
                    (wv / absmean.max(1e-30)).round().clamp(-1.0, 1.0) as i32
                } else if wv >= 0.0 {
                    1
                } else {
                    -1
                };
                let bin = &mut mag_bins[mag_bin(wv.abs() / absmean.max(1e-30))];
                bin.0 += 1;
                if tval == 0 {
                    zeros += 1;
                    bin.2 += 1;
                } else {
                    let same = (tval > 0) == (wv >= 0.0);
                    agree += same as u64;
                    bin.1 += (!same) as u64;
                    if wv.abs() >= absmean {
                        agree_large += same as u64;
                        n_large += 1;
                    }
                }
                naive_agree += (tval == naive) as u64;
                let d = wv - deq;
                err_b += (d * d) as f64;
                let dn = wv - naive as f32 * absmean;
                err_n += (dn * dn) as f64;
                let dr = wv - naive_at(wv, row_absmean[r]);
                err_row += (dr * dr) as f64;
                let dt = wv - naive_at(wv, tensor_absmean);
                err_tensor += (dt * dt) as f64;
                norm += (wv * wv) as f64;
            }
        }
    }
    let n = (rows * groups) as f64;
    let corr = (n * sxy - sx * sy) / ((n * sxx - sx * sx).sqrt() * (n * syy - sy * sy).sqrt());
    let total = (rows * cols) as u64;
    let nonzero = total - zeros;
    let (ratio_absmean_med, ratio_absmean_iqr) = median_iqr(&mut ratio_absmean);
    let (ratio_rms_med, _) = median_iqr(&mut ratio_rms);
    let (ratio_ls_med, ratio_ls_iqr) = median_iqr(&mut ratio_ls);
    row.base = Some(BaseStats {
        corr_s_absmean: corr as f32,
        ratio_absmean_med,
        ratio_absmean_iqr,
        ratio_rms_med,
        ratio_ls_med,
        ratio_ls_iqr,
        sign_agree: agree as f32 / nonzero.max(1) as f32,
        sign_agree_large: agree_large as f32 / n_large.max(1) as f32,
        zero_frac: zeros as f32 / total as f32,
        naive_agree: naive_agree as f32 / total as f32,
        rel_err_bonsai: (err_b / norm).sqrt() as f32,
        rel_err_naive: (err_n / norm).sqrt() as f32,
        mag_bins,
        rel_err_naive_row: (err_row / norm).sqrt() as f32,
        rel_err_naive_tensor: (err_tensor / norm).sqrt() as f32,
    });
    row
}

const CSV_HEADER: &str = "name,kind,layer,rows,cols,code_hist,symmetric_frac,s_mean,s_cv,between_row_var_frac,row_cv_mean,colgroup_cv_mean,corr_s_absmean,ratio_absmean_med,ratio_absmean_iqr,ratio_rms_med,ratio_ls_med,ratio_ls_iqr,sign_agree,sign_agree_large,zero_frac,naive_agree,rel_err_bonsai,rel_err_naive,rel_err_naive_row,rel_err_naive_tensor,mag_bin_count,mag_bin_flip,mag_bin_zero,x_sign_agree,x_zero_frac,x_zero_other_pos,x_corr_s,x_ratio_s_med";

fn csv_line(r: &Row) -> String {
    let hist = r
        .hist
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(";");
    let layer = r.layer.map(|l| l.to_string()).unwrap_or_default();
    let mut line = format!(
        "{},{},{},{},{},{},{:.4},{:.6e},{:.4},{:.4},{:.4},{:.4}",
        r.name,
        r.kind,
        layer,
        r.rows,
        r.cols,
        hist,
        r.symmetric_frac,
        r.s_mean,
        r.s_cv,
        r.between_row_var_frac,
        r.row_cv_mean,
        r.colgroup_cv_mean
    );
    match &r.base {
        Some(b) => line.push_str(&format!(
            ",{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4},{:.4}",
            b.corr_s_absmean,
            b.ratio_absmean_med,
            b.ratio_absmean_iqr,
            b.ratio_rms_med,
            b.ratio_ls_med,
            b.ratio_ls_iqr,
            b.sign_agree,
            b.sign_agree_large,
            b.zero_frac,
            b.naive_agree,
            b.rel_err_bonsai,
            b.rel_err_naive
        )),
        None => line.push_str(&",".repeat(12)),
    }
    match &r.base {
        Some(b) => line.push_str(&format!(
            ",{:.4},{:.4}",
            b.rel_err_naive_row, b.rel_err_naive_tensor
        )),
        None => line.push_str(",,"),
    }
    if let Some(b) = &r.base {
        for idx in 0..3 {
            let col = b
                .mag_bins
                .iter()
                .map(|bin| [bin.0, bin.1, bin.2][idx].to_string())
                .collect::<Vec<_>>()
                .join(";");
            line.push(',');
            line.push_str(&col);
        }
    } else {
        line.push_str(",,,");
    }
    match &r.cross {
        Some(x) => line.push_str(&format!(
            ",{:.4},{:.4},{:.4},{:.4},{:.4}",
            x.sign_agree, x.zero_frac, x.zero_other_pos, x.corr_s, x.ratio_s_med
        )),
        None => line.push_str(",,,,,"),
    }
    line
}

fn print_row(r: &Row) {
    let total: u64 = r.hist.iter().sum();
    let hist = r
        .hist
        .iter()
        .map(|&h| format!("{:.3}", h as f64 / total as f64))
        .collect::<Vec<_>>()
        .join("/");
    println!(
        "{:<58} {:>6}x{:<5} codes={} sym={:.3} s_mean={:.3e} s_cv={:.3} between_row={:.3} row_cv={:.3} colgrp_cv={:.3}",
        r.name, r.rows, r.cols, hist, r.symmetric_frac, r.s_mean, r.s_cv, r.between_row_var_frac, r.row_cv_mean, r.colgroup_cv_mean
    );
    if let Some(b) = &r.base {
        println!(
            "{:<58} base: corr(s,absmean)={:.3} s/absmean={:.3}±{:.3} s/rms={:.3} s/s_ls={:.3}±{:.3} sign_agree={:.4} (|w|>=absmean: {:.4}) zero={:.3} naive_agree={:.4} rel_err={:.4} naive_rel_err={:.4}",
            "", b.corr_s_absmean, b.ratio_absmean_med, b.ratio_absmean_iqr, b.ratio_rms_med, b.ratio_ls_med, b.ratio_ls_iqr, b.sign_agree, b.sign_agree_large, b.zero_frac, b.naive_agree, b.rel_err_bonsai, b.rel_err_naive
        );
        let bins = b
            .mag_bins
            .iter()
            .zip(MAG_BINS.iter())
            .map(|(&(n, flip, zero), &edge)| {
                format!(
                    "<{edge}: n={:.3} flip={:.3} zero={:.3}",
                    n as f64 / total as f64,
                    flip as f64 / n.max(1) as f64,
                    zero as f64 / n.max(1) as f64
                )
            })
            .collect::<Vec<_>>()
            .join(" | ");
        println!("{:<58} |w|/absmean bins: {bins}", "");
        println!(
            "{:<58} naive rel_err by scale granularity: g128={:.4} row={:.4} tensor={:.4}",
            "", b.rel_err_naive, b.rel_err_naive_row, b.rel_err_naive_tensor
        );
    }
    if let Some(x) = &r.cross {
        println!(
            "{:<58} cross-pack: sign_agree(nonzero)={:.4} zero_frac={:.3} zero_other_pos={:.3} corr_s={:.3} s_ratio={:.3}",
            "", x.sign_agree, x.zero_frac, x.zero_other_pos, x.corr_s, x.ratio_s_med
        );
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let cfg =
        MlxQuantConfig::from_config_json(&fs::read_to_string(args.pack.join("config.json"))?)?;
    let file = args.pack.join("model.safetensors");
    let (header, _) = read_header_pub(&file)?;
    let names: Vec<String> = quantized_tensor_names(&header)
        .into_iter()
        .filter(|n| n.starts_with("language_model."))
        .filter(|n| {
            if args.all {
                return true;
            }
            let (_, layer) = classify(n);
            match layer {
                None => true,
                Some(l) => args.layers.as_deref().unwrap_or(&[0, 1, 3]).contains(&l),
            }
        })
        .collect();
    let base = args.base.as_deref().map(BaseIndex::open).transpose()?;
    let other = args
        .other
        .as_ref()
        .map(|dir| -> Result<_, Box<dyn Error>> {
            let cfg =
                MlxQuantConfig::from_config_json(&fs::read_to_string(dir.join("config.json"))?)?;
            Ok((dir.join("model.safetensors"), cfg))
        })
        .transpose()?;
    println!(
        "pack {:?}: bits={} group={} tensors={} base={}",
        args.pack,
        cfg.bits,
        cfg.group_size,
        names.len(),
        base.is_some()
    );

    let mut csv = args.csv.as_ref().map(fs::File::create).transpose()?;
    if let Some(f) = csv.as_mut() {
        writeln!(f, "{CSV_HEADER}")?;
    }
    for name in &names {
        let t = load_quantized(&file, name, cfg)?;
        let w = base.as_ref().and_then(|b| b.load(&base_name(name)));
        let o = other
            .as_ref()
            .map(|(path, ocfg)| load_quantized(path, name, *ocfg))
            .transpose()?;
        let row = analyse(name, &t, w.as_ref(), o.as_ref());
        print_row(&row);
        if let Some(f) = csv.as_mut() {
            writeln!(f, "{}", csv_line(&row))?;
        }
    }
    Ok(())
}
