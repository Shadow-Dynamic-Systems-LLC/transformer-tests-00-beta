import numpy as np

# -------------------------
# 1. Scaling law definitions
# -------------------------

def s_smoothquant_original(A, B, alpha):
    """
    SmoothQuant-Original:
        s_orig = A^alpha / B^(1 - alpha)
    A, B: shape (C,) arrays of per-channel maxima
    alpha: scalar in [0, 1]
    """
    return (A ** alpha) / (B ** (1.0 - alpha))

def s_smoothquant_complementary(A, B, alpha):
    """
    SmoothQuant-Complementary:
        s_comp = (A / B)^alpha
    """
    return (A / B) ** alpha


# -------------------------
# 2. Quantization utilities
# -------------------------

def uniform_symmetric_quantize(x, bits, axis=None, eps=1e-8):
    """
    Symmetric uniform quantization around zero.
    Per-axis max scaling if axis is not None, otherwise global.
    
    Returns:
        x_q: quantized tensor (same shape)
        scale: scale factor(s) used (so x_q * scale ~ x)
    """
    qmax = 2 ** (bits - 1) - 1  # e.g., 127 for 8-bit

    if axis is None:
        max_abs = np.max(np.abs(x)) + eps
        scale = max_abs / qmax
        x_int = np.clip(np.round(x / scale), -qmax, qmax)
        return x_int, scale
    else:
        max_abs = np.max(np.abs(x), axis=axis, keepdims=True) + eps
        scale = max_abs / qmax
        x_int = np.clip(np.round(x / scale), -qmax, qmax)
        return x_int, scale


# -------------------------
# 3. Synthetic data generator
# -------------------------

def generate_channel_batch(
    batch_size=16,
    dim_in=1024,
    dim_out=1024,
    n_channels=64,
    mode="gaussian",
    rng=None
):
    """
    Generate synthetic X, W for many 'channels' (e.g., columns or rows).
    We'll treat channels as the output dimension (dim_out).
    
    Returns:
        X: (batch_size, dim_in)
        W: (dim_in, dim_out)
    """
    if rng is None:
        rng = np.random.default_rng()

    if mode == "gaussian":
        X = rng.normal(loc=0.0, scale=1.0, size=(batch_size, dim_in)).astype(np.float32)
        W = rng.normal(loc=0.0, scale=1.0, size=(dim_in, dim_out)).astype(np.float32)
    elif mode == "gaussian_mixed":
        # Example: broaden scales per-channel
        X = rng.normal(loc=0.0, scale=1.0, size=(batch_size, dim_in)).astype(np.float32)
        scales = rng.lognormal(mean=0.0, sigma=1.0, size=(dim_out,)).astype(np.float32)
        W = rng.normal(loc=0.0, scale=1.0, size=(dim_in, dim_out)).astype(np.float32) * scales
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return X, W


# -------------------------
# 4. Core evaluation loop
# -------------------------

def eval_scaling_family(
    X, W, alpha_grid, bits=8, scaling_variant="orig"
):
    """
    Evaluate a scaling family on given X, W for multiple alpha values.
    
    Returns dict:
        {
          "alpha": [...],
          "max_X_prime": [...],
          "max_W_prime": [...],
          "ratio_max_XW": [...],
          "mse_error": [...],      # quantization-induced MSE on XW
        }
    """
    results = {
        "alpha": [],
        "max_X_prime": [],
        "max_W_prime": [],
        "ratio_max_XW": [],
        "mse_error": [],
    }

    # Original full-precision output
    Y_fp = X @ W   # (batch, out)

    # Per-channel maxima A_j (activations) and B_j (weights)
    # Here treat channels as output dim (columns of W, columns of Y)
    # A_j: max over batch+in dims of X projection onto channel j
    # For simplicity, approximate A_j by per-output activation max of Y: not exact,
    # but good enough to compare scaling laws.
    A = np.max(np.abs(Y_fp), axis=0)  # (dim_out,)
    B = np.max(np.abs(W), axis=0)     # (dim_out,)

    # Avoid zeros
    A = np.maximum(A, 1e-8)
    B = np.maximum(B, 1e-8)

    for alpha in alpha_grid:
        if scaling_variant == "orig":
            s = s_smoothquant_original(A, B, alpha)
        elif scaling_variant == "comp":
            s = s_smoothquant_complementary(A, B, alpha)
        else:
            raise ValueError("scaling_variant must be 'orig' or 'comp'")

        # Reshape s for broadcasting over batch / in dims
        s_vec = s.astype(np.float32)
        s_vec_1 = s_vec[np.newaxis, :]         # for Y or W (dim_out)
        # NOTE: we're effectively scaling outputs and weights, not raw X,
        # because we derived A from Y. For a more faithful test, compute A
        # from X pre-proj; this is an implementation choice.

        # Scale
        Y_prime = Y_fp / s_vec_1
        W_prime = W * s_vec

        # Measure max magnitudes after scaling
        max_X_prime = np.max(np.abs(Y_prime))  # global
        max_W_prime = np.max(np.abs(W_prime))  # global

        # Ratio of per-channel maxima (post scaling)
        A_prime = np.max(np.abs(Y_prime), axis=0)
        B_prime = np.max(np.abs(W_prime), axis=0)
        ratio = np.mean(A_prime / (B_prime + 1e-8))

        # Quantize both and reconstruct
        Y_prime_q_int, scale_Y = uniform_symmetric_quantize(
            Y_prime, bits=bits, axis=None
        )
        W_prime_q_int, scale_W = uniform_symmetric_quantize(
            W_prime, bits=bits, axis=0
        )

        # Dequantize
        Y_prime_q = Y_prime_q_int * scale_Y
        W_prime_q = W_prime_q_int * scale_W

        # Reconstruct approximate output
        Y_rec = Y_prime_q * s_vec_1  # undo Y scaling
        # (If you chose to quantize X′ and W′ separately instead, recompute Y_rec = X′_q @ W′_q.)

        # MSE error vs full precision
        mse = np.mean((Y_fp - Y_rec) ** 2)

        # Store
        results["alpha"].append(alpha)
        results["max_X_prime"].append(max_X_prime)
        results["max_W_prime"].append(max_W_prime)
        results["ratio_max_XW"].append(ratio)
        results["mse_error"].append(mse)

    return results


# -------------------------
# 5. Running the comparison
# -------------------------

def run_comparison(
    n_trials=20,
    batch_size=16,
    dim_in=1024,
    dim_out=1024,
    bits=8,
    mode="gaussian_mixed",
    alpha_grid=None,
    rng=None,
):
    if alpha_grid is None:
        alpha_grid = np.linspace(0.0, 1.0, num=9)  # 0.0, 0.125, ..., 1.0
    if rng is None:
        rng = np.random.default_rng()

    # Accumulate metrics across trials
    metrics = {
        "orig": {k: [] for k in ["alpha", "max_X_prime", "max_W_prime", "ratio_max_XW", "mse_error"]},
        "comp": {k: [] for k in ["alpha", "max_X_prime", "max_W_prime", "ratio_max_XW", "mse_error"]},
    }

    for t in range(n_trials):
        X, W = generate_channel_batch(
            batch_size=batch_size,
            dim_in=dim_in,
            dim_out=dim_out,
            mode=mode,
            rng=rng,
        )

        res_orig = eval_scaling_family(X, W, alpha_grid, bits=bits, scaling_variant="orig")
        res_comp = eval_scaling_family(X, W, alpha_grid, bits=bits, scaling_variant="comp")

        # Append per-alpha vectors for each trial
        for k in metrics["orig"]:
            metrics["orig"][k].append(np.array(res_orig[k]))
            metrics["comp"][k].append(np.array(res_comp[k]))

    # Convert to arrays: shape (n_trials, len(alpha_grid))
    for fam in ["orig", "comp"]:
        for k in metrics[fam]:
            metrics[fam][k] = np.stack(metrics[fam][k], axis=0)

    return alpha_grid, metrics


# -------------------------
# 6. Example usage & plotting hooks
# -------------------------

if __name__ == "__main__":
    alpha_grid, metrics = run_comparison()

    # Example: average MSE vs alpha for both families
    mse_orig_mean = metrics["orig"]["mse_error"].mean(axis=0)
    mse_comp_mean = metrics["comp"]["mse_error"].mean(axis=0)

    print("alpha:", alpha_grid)
    print("MSE (orig):", mse_orig_mean)
    print("MSE (comp):", mse_comp_mean)

    # In a notebook, you’d do something like:
    # import matplotlib.pyplot as plt
    # plt.plot(alpha_grid, mse_orig_mean, label="SQ-Orig")
    # plt.plot(alpha_grid, mse_comp_mean, label="SQ-Comp")
    # plt.xlabel("alpha")
    # plt.ylabel("MSE (XW vs quantized)")
    # plt.legend()
    # plt.show()
