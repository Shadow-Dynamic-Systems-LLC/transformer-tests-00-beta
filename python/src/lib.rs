//! Python bindings for SDS Quantization ternary inference engine
//!
//! This module provides PyO3 bindings to expose the Rust ternary inference
//! engine to Python for accuracy comparison against HuggingFace baselines.

use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
use numpy::{PyReadonlyArray1, PyReadonlyArray2};

use std::path::Path;

// Use explicit path to avoid name collision with this crate
use ::sds_quantization::{
    // Inference
    InferenceEngine, SamplingConfig, GenerationConfig,
    GenerationResult, StopReason,
    // Model
    TernaryModel, TernaryModelConfig,
    // Weight loading
    WeightContainer, ModelLoader, LoaderConfig, WeightNames,
    // Calibration
    CalibrationMetadata,
};

// ============================================================================
// Configuration Classes
// ============================================================================

/// Python wrapper for TernaryModelConfig
#[pyclass(name = "TernaryModelConfig")]
#[derive(Clone)]
pub struct PyTernaryModelConfig {
    inner: TernaryModelConfig,
}

#[pymethods]
impl PyTernaryModelConfig {
    /// Create GPT-2 Small configuration (117M params)
    #[staticmethod]
    fn gpt2_small() -> Self {
        Self {
            inner: TernaryModelConfig::gpt2_small(),
        }
    }

    /// Create TinyLlama configuration (1.1B params)
    #[staticmethod]
    fn tiny_llama() -> Self {
        Self {
            inner: TernaryModelConfig::tiny_llama(),
        }
    }

    /// Create SmolLM3-3B configuration
    #[staticmethod]
    fn smollm3_3b() -> Self {
        Self {
            inner: TernaryModelConfig::smollm3_3b(),
        }
    }

    /// Vocabulary size
    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }

    /// Model dimension
    #[getter]
    fn d_model(&self) -> usize {
        self.inner.d_model
    }

    /// Number of layers
    #[getter]
    fn n_layers(&self) -> usize {
        self.inner.n_layers
    }

    /// Number of attention heads
    #[getter]
    fn n_heads(&self) -> usize {
        self.inner.n_heads
    }

    /// Maximum sequence length
    #[getter]
    fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len
    }

    fn __repr__(&self) -> String {
        format!(
            "TernaryModelConfig(vocab_size={}, d_model={}, n_layers={}, n_heads={})",
            self.inner.vocab_size,
            self.inner.d_model,
            self.inner.n_layers,
            self.inner.n_heads,
        )
    }
}

/// Python wrapper for GenerationConfig
#[pyclass(name = "GenerationConfig")]
#[derive(Clone)]
pub struct PyGenerationConfig {
    inner: GenerationConfig,
}

#[pymethods]
impl PyGenerationConfig {
    /// Create a new generation configuration
    ///
    /// # Arguments
    /// * `max_tokens` - Maximum tokens to generate (default: 100)
    /// * `temperature` - Sampling temperature (default: 1.0)
    /// * `top_k` - Top-k sampling parameter (optional)
    /// * `top_p` - Top-p (nucleus) sampling parameter (optional)
    /// * `seed` - Random seed for reproducibility (optional)
    #[new]
    #[pyo3(signature = (max_tokens=100, temperature=1.0, top_k=None, top_p=None, seed=None))]
    fn new(
        max_tokens: usize,
        temperature: f32,
        top_k: Option<usize>,
        top_p: Option<f32>,
        seed: Option<u64>,
    ) -> Self {
        let mut sampling = match (top_k, top_p) {
            (Some(k), Some(p)) => SamplingConfig::top_kp(k, p),
            (Some(k), None) => SamplingConfig::top_k(k),
            (None, Some(p)) => SamplingConfig::top_p(p),
            (None, None) => SamplingConfig::greedy(),
        };

        sampling = sampling.with_temperature(temperature);

        if let Some(s) = seed {
            sampling = sampling.with_seed(s);
        }

        Self {
            inner: GenerationConfig::new(max_tokens).with_sampling(sampling),
        }
    }

    /// Add EOS token stopping condition
    fn with_eos_token(&mut self, eos_token: u32) {
        self.inner = self.inner.clone().with_eos_token(eos_token);
    }

    /// Set whether to include prompt in output
    fn with_include_prompt(&mut self, include: bool) {
        self.inner = self.inner.clone().with_include_prompt(include);
    }

    /// Maximum tokens to generate
    #[getter]
    fn max_tokens(&self) -> usize {
        self.inner.max_tokens
    }

    fn __repr__(&self) -> String {
        format!(
            "GenerationConfig(max_tokens={}, include_prompt={})",
            self.inner.max_tokens, self.inner.include_prompt
        )
    }
}

// ============================================================================
// Generation Result
// ============================================================================

/// Result from text generation
#[pyclass(name = "GenerationResult")]
pub struct PyGenerationResult {
    /// Generated token IDs
    #[pyo3(get)]
    tokens: Vec<u32>,
    /// Number of tokens generated (excluding prompt)
    #[pyo3(get)]
    generated_count: usize,
    /// Stop reason as string
    #[pyo3(get)]
    stop_reason: String,
    /// Total time in milliseconds
    #[pyo3(get)]
    total_time_ms: u64,
    /// Tokens per second
    #[pyo3(get)]
    tokens_per_second: f32,
    /// Prompt token count
    #[pyo3(get)]
    prompt_tokens: usize,
}

impl From<GenerationResult> for PyGenerationResult {
    fn from(result: GenerationResult) -> Self {
        let stop_reason = match result.stop_reason {
            StopReason::MaxTokens => "max_tokens".to_string(),
            StopReason::EosToken => "eos_token".to_string(),
            StopReason::StopToken(t) => format!("stop_token_{}", t),
            StopReason::ContextLength => "context_length".to_string(),
        };

        Self {
            tokens: result.tokens,
            generated_count: result.generated_count,
            stop_reason,
            total_time_ms: result.stats.total_time_ms,
            tokens_per_second: result.stats.tokens_per_second,
            prompt_tokens: result.stats.prompt_tokens,
        }
    }
}

#[pymethods]
impl PyGenerationResult {
    fn __repr__(&self) -> String {
        format!(
            "GenerationResult(tokens={}, generated={}, stop_reason='{}', tok/s={:.1})",
            self.tokens.len(),
            self.generated_count,
            self.stop_reason,
            self.tokens_per_second
        )
    }
}

// ============================================================================
// Model Wrapper
// ============================================================================

/// Python wrapper for TernaryModel
#[pyclass(name = "TernaryModel")]
pub struct PyTernaryModel {
    inner: Option<TernaryModel>,
}

#[pymethods]
impl PyTernaryModel {
    /// Vocabulary size
    #[getter]
    fn vocab_size(&self) -> PyResult<usize> {
        self.inner
            .as_ref()
            .map(|m| m.vocab_size())
            .ok_or_else(|| PyValueError::new_err("Model has been released"))
    }

    /// Model dimension
    #[getter]
    fn d_model(&self) -> PyResult<usize> {
        self.inner
            .as_ref()
            .map(|m| m.d_model())
            .ok_or_else(|| PyValueError::new_err("Model has been released"))
    }

    /// Number of layers
    #[getter]
    fn n_layers(&self) -> PyResult<usize> {
        self.inner
            .as_ref()
            .map(|m| m.n_layers())
            .ok_or_else(|| PyValueError::new_err("Model has been released"))
    }

    /// Memory usage in bytes
    #[getter]
    fn memory_bytes(&self) -> PyResult<usize> {
        self.inner
            .as_ref()
            .map(|m| m.memory_bytes())
            .ok_or_else(|| PyValueError::new_err("Model has been released"))
    }

    /// Release the model to free memory
    fn release(&mut self) {
        self.inner = None;
    }

    /// Check if model is still valid
    fn is_valid(&self) -> bool {
        self.inner.is_some()
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            Some(m) => format!(
                "TernaryModel(vocab_size={}, d_model={}, n_layers={})",
                m.vocab_size(),
                m.d_model(),
                m.n_layers()
            ),
            None => "TernaryModel(released)".to_string(),
        }
    }
}

// ============================================================================
// Inference Engine
// ============================================================================

/// Inference engine for ternary transformer models
#[pyclass(name = "InferenceEngine")]
pub struct PyInferenceEngine {
    inner: Option<InferenceEngine>,
}

#[pymethods]
impl PyInferenceEngine {
    /// Create a new inference engine from a model
    #[new]
    fn new(model: &mut PyTernaryModel) -> PyResult<Self> {
        let m = model
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("Model has been released or already used"))?;

        Ok(Self {
            inner: Some(InferenceEngine::new(m)),
        })
    }

    /// Generate tokens from prompt token IDs
    ///
    /// # Arguments
    /// * `prompt_tokens` - List of input token IDs
    /// * `config` - Generation configuration
    ///
    /// # Returns
    /// GenerationResult with generated tokens and statistics
    fn generate(
        &mut self,
        prompt_tokens: Vec<u32>,
        config: &PyGenerationConfig,
    ) -> PyResult<PyGenerationResult> {
        let engine = self
            .inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("Engine has been released"))?;

        let result = engine.generate(&prompt_tokens, &config.inner);
        Ok(PyGenerationResult::from(result))
    }

    /// Compute perplexity on a token sequence
    ///
    /// # Arguments
    /// * `tokens` - Token sequence
    ///
    /// # Returns
    /// Perplexity score (lower is better)
    fn compute_perplexity(&self, tokens: Vec<u32>) -> PyResult<f32> {
        let engine = self
            .inner
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("Engine has been released"))?;

        Ok(engine.compute_perplexity(&tokens))
    }

    /// Set random seed for reproducibility
    fn set_seed(&mut self, seed: u64) -> PyResult<()> {
        let engine = self
            .inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("Engine has been released"))?;

        engine.set_seed(seed);
        Ok(())
    }

    /// Get vocabulary size
    #[getter]
    fn vocab_size(&self) -> PyResult<usize> {
        self.inner
            .as_ref()
            .map(|e| e.vocab_size())
            .ok_or_else(|| PyValueError::new_err("Engine has been released"))
    }

    /// Release the engine to free memory
    fn release(&mut self) {
        self.inner = None;
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            Some(e) => format!("InferenceEngine(vocab_size={})", e.vocab_size()),
            None => "InferenceEngine(released)".to_string(),
        }
    }
}

// ============================================================================
// Weight Loading
// ============================================================================

/// Container for model weights
#[pyclass(name = "WeightContainer")]
pub struct PyWeightContainer {
    inner: WeightContainer,
}

#[pymethods]
impl PyWeightContainer {
    /// Create an empty weight container
    #[new]
    fn new() -> Self {
        Self {
            inner: WeightContainer::new(),
        }
    }

    /// Add a 2D weight matrix from numpy array
    ///
    /// # Arguments
    /// * `name` - Weight name (e.g., "wte.weight")
    /// * `weight` - 2D numpy array of float32
    fn add_weight(&mut self, name: &str, weight: PyReadonlyArray2<f32>) {
        let arr = weight.as_array().to_owned();
        self.inner.add_weight(name, arr);
    }

    /// Add a 1D weight vector from numpy array
    ///
    /// # Arguments
    /// * `name` - Weight name (e.g., "ln_f.weight")
    /// * `weight` - 1D numpy array of float32
    fn add_weight_1d(&mut self, name: &str, weight: PyReadonlyArray1<f32>) {
        let arr = weight.as_array().to_owned();
        self.inner.add_weight_1d(name, arr);
    }

    /// Check if a weight exists
    fn has_weight(&self, name: &str) -> bool {
        self.inner.has_weight(name)
    }

    /// Get list of weight names
    fn weight_names(&self) -> Vec<String> {
        self.inner.weight_names().map(String::from).collect()
    }

    /// Number of weights in container
    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn __repr__(&self) -> String {
        format!("WeightContainer(weights={})", self.inner.len())
    }
}

/// Model loader for building TernaryModel from weights
#[pyclass(name = "ModelLoader")]
pub struct PyModelLoader;

#[pymethods]
impl PyModelLoader {
    #[new]
    fn new() -> Self {
        Self
    }

    /// Build a TernaryModel from weights
    ///
    /// # Arguments
    /// * `weights` - WeightContainer with loaded weights
    /// * `config` - TernaryModelConfig for the model architecture
    /// * `naming` - Weight naming convention: "gpt2", "llama", or "smollm3"
    ///
    /// # Returns
    /// TernaryModel ready for inference
    #[staticmethod]
    fn build_model(
        weights: &mut PyWeightContainer,
        config: &PyTernaryModelConfig,
        naming: &str,
    ) -> PyResult<PyTernaryModel> {
        let weight_names = match naming.to_lowercase().as_str() {
            "gpt2" => WeightNames::gpt2(),
            "llama" | "tinyllama" => WeightNames::llama(),
            "smollm3" => WeightNames::smollm3(),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown naming convention: '{}'. Use 'gpt2', 'llama', or 'smollm3'",
                    naming
                )))
            }
        };

        let loader_config = LoaderConfig::default();

        // Take the inner WeightContainer and replace with empty
        let container = std::mem::take(&mut weights.inner);

        let model = ModelLoader::build_model(
            container,
            config.inner.clone(),
            &loader_config,
            &weight_names,
        )
        .map_err(|e| PyValueError::new_err(format!("Failed to build model: {:?}", e)))?;

        Ok(PyTernaryModel { inner: Some(model) })
    }

    /// Build a TernaryModel from weights with QTC calibration
    ///
    /// This method loads calibration data from a QTC file and applies
    /// per-channel scales to each TernaryLinear layer for better accuracy.
    ///
    /// # Arguments
    /// * `weights` - WeightContainer with loaded weights
    /// * `config` - TernaryModelConfig for the model architecture
    /// * `naming` - Weight naming convention: "gpt2", "llama", or "smollm3"
    /// * `qtc_path` - Path to QTC calibration file
    ///
    /// # Returns
    /// TernaryModel with calibrated per-channel scales
    #[staticmethod]
    fn build_model_with_calibration(
        weights: &mut PyWeightContainer,
        config: &PyTernaryModelConfig,
        naming: &str,
        qtc_path: &str,
    ) -> PyResult<PyTernaryModel> {
        let weight_names = match naming.to_lowercase().as_str() {
            "gpt2" => WeightNames::gpt2(),
            "llama" | "tinyllama" => WeightNames::llama(),
            "smollm3" => WeightNames::smollm3(),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown naming convention: '{}'. Use 'gpt2', 'llama', or 'smollm3'",
                    naming
                )))
            }
        };

        // Load calibration from QTC file
        let calibration = CalibrationMetadata::load(Path::new(qtc_path))
            .map_err(|e| PyValueError::new_err(format!("Failed to load QTC file: {:?}", e)))?;

        let loader_config = LoaderConfig::default();

        // Take the inner WeightContainer and replace with empty
        let container = std::mem::take(&mut weights.inner);

        let model = ModelLoader::build_model_with_calibration(
            container,
            config.inner.clone(),
            &loader_config,
            &weight_names,
            &calibration,
        )
        .map_err(|e| PyValueError::new_err(format!("Failed to build model: {:?}", e)))?;

        Ok(PyTernaryModel { inner: Some(model) })
    }
}

// ============================================================================
// Module Registration
// ============================================================================

/// SDS Quantization Python bindings
#[pymodule]
fn sds_quantization(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Configuration classes
    m.add_class::<PyTernaryModelConfig>()?;
    m.add_class::<PyGenerationConfig>()?;

    // Result classes
    m.add_class::<PyGenerationResult>()?;

    // Model classes
    m.add_class::<PyTernaryModel>()?;
    m.add_class::<PyInferenceEngine>()?;

    // Weight loading
    m.add_class::<PyWeightContainer>()?;
    m.add_class::<PyModelLoader>()?;

    // Convenience functions
    m.add_function(wrap_pyfunction!(gpt2_config, m)?)?;
    m.add_function(wrap_pyfunction!(tiny_llama_config, m)?)?;
    m.add_function(wrap_pyfunction!(smollm3_config, m)?)?;

    Ok(())
}

/// Get GPT-2 Small model configuration
#[pyfunction]
fn gpt2_config() -> PyTernaryModelConfig {
    PyTernaryModelConfig::gpt2_small()
}

/// Get TinyLlama model configuration
#[pyfunction]
fn tiny_llama_config() -> PyTernaryModelConfig {
    PyTernaryModelConfig::tiny_llama()
}

/// Get SmolLM3-3B model configuration
#[pyfunction]
fn smollm3_config() -> PyTernaryModelConfig {
    PyTernaryModelConfig::smollm3_3b()
}
