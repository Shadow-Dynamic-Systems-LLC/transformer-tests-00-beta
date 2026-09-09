//! SDS Quantization Library
//!
//! This library implements the Shadow Dynamic Systems (SDS) quantization specifications
//! including SQ-Split and SQ-Unified scaling laws, uniform symmetric quantization,
//! vector alpha calibration, neural network layers, and evaluation functions for
//! testing quantization quality.

pub mod scaling;
pub mod quantization;
pub mod evaluation;
pub mod data_generation;
pub mod comparison;
pub mod calibration;
pub mod layers;
pub mod attention;
pub mod kv_cache;
pub mod attention_calibration;
pub mod kernels;
pub mod ternary;
pub mod norms;
pub mod transformer;
pub mod weight_loader;
pub mod safetensors;
pub mod moe;
pub mod gemma4;
pub mod bitnet;
pub mod inference;
pub mod rope;
pub mod gemma4_generate;
pub mod mlx_quant;
pub mod bonsai;

pub use scaling::{sq_split, sq_unified};
pub use quantization::{uniform_symmetric_quantize, QuantizationResult};
pub use evaluation::{evaluate_scaling_family, ScalingVariant, EvaluationResults};
pub use data_generation::{generate_channel_batch, GenerationMode};
pub use comparison::{
    compare_scaling_families, compare_distributions, analyze_alpha_sensitivity,
    print_comparison_report, ComparisonReport, DistributionAnalysis, AlphaSensitivity,
};
pub use calibration::{
    calibrate_projection, compute_channel_statistics, compute_model_hash,
    new_calibration_metadata, CalibrationMetadata, CalibrationStrategy,
    ChannelStatistics, ProjectionCalibration,
};
pub use layers::{
    QuantizedLinear, TernaryLinear, TernaryMethod,
    TernaryFFN, FFNActivation, FFNType,
};
pub use attention::{TernaryAttention, TernaryAttentionConfig, QKNorm, broadcast_kv};
pub use kernels::Dispatch;
pub use ternary::{
    Ternary, TernaryTensor, ternary_a_quantize, ternary_b_quantize,
    ternary_a_quantize_per_channel, compute_ternary_metrics, TernaryQuantizationMetrics,
};
pub use norms::{
    RMSNorm, LayerNorm, gelu, silu, relu, gelu_array, silu_array, relu_array,
    softmax_1d, softmax_2d,
};
pub use transformer::{
    TernaryBlock, TernaryBlockConfig, TernaryModel, TernaryModelConfig,
    Norm, NormType,
};
pub use weight_loader::{
    ModelLoader, LoaderConfig, WeightContainer, WeightNames, LoadError,
    load_binary_weights, load_binary_weights_1d,
};
pub use inference::{
    InferenceEngine, SamplingConfig, SamplingStrategy, GenerationConfig,
    GenerationResult, GenerationStats, StopCondition, StopReason, BatchGenerator,
};
pub use rope::{RoPEConfig, RoPECache, RoPEScaling, rotate_half};
