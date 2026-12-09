use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::model::Model;

/// Audio format and block sizing used to initialize audio processing.
///
/// Use AudioConfig.optimal() as a starting point, then adjust fields
/// to match your audio stream.
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk", get_all, set_all, from_py_object)]
#[derive(Clone)]
pub struct AudioConfig {
    /// Sample rate in Hz (8000 - 192000)
    pub sample_rate: u32,
    /// Number of samples per audio block (the maximum, if `variable_block_size` is True).
    /// Note that using a non-optimal block size increases latency.
    pub block_size: usize,
    /// Allows calls shorter than block_size at the cost of added latency.
    /// Calls larger than block_size are always rejected.
    pub variable_block_size: bool,
}

#[gen_stub_pymethods]
#[pymethods]
impl AudioConfig {
    /// Create a new AudioConfig instance.
    ///
    /// Args:
    ///     sample_rate: Sample rate in Hz (8000 - 192000)
    ///     block_size: Number of samples per audio block (the maximum, if variable_block_size is True).
    ///     variable_block_size: Allow calls shorter than block_size (default: False).
    ///         Calls larger than block_size are always rejected.
    #[new]
    #[pyo3(signature = (sample_rate, block_size, variable_block_size=false))]
    fn new(sample_rate: u32, block_size: usize, variable_block_size: bool) -> Self {
        Self {
            sample_rate,
            block_size,
            variable_block_size,
        }
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "AudioConfig(sample_rate={}, block_size={}, variable_block_size={})",
            self.sample_rate,
            self.block_size,
            self.variable_block_size.into_pyobject(py)?.repr()?,
        ))
    }

    /// Returns an AudioConfig pre-filled with the model's optimal settings.
    ///
    /// This method provides a convenient way to create a config with optimal defaults
    /// while allowing you to override specific parameters as needed.
    ///
    /// Args:
    ///     model: The Model instance to get optimal config for
    ///     sample_rate: Custom sample rate in Hz. If None, uses the model's optimal sample rate (default: None)
    ///     block_size: Custom number of samples per audio block (the maximum, if variable_block_size is True).
    ///         If None, uses the optimal block size for the sample rate (default: None).
    ///         A non-optimal block size increases latency.
    ///     variable_block_size: Allow calls shorter than block_size (default: False).
    ///         Calls larger than block_size are always rejected.
    ///
    /// Returns:
    ///     AudioConfig with optimal settings for the given model.
    ///
    /// Example:
    ///     >>> # Use all optimal defaults
    ///     >>> config = AudioConfig.optimal(model)
    ///     >>> # Use a custom sample rate (optimal block size calculated automatically)
    ///     >>> config = AudioConfig.optimal(model, sample_rate=44100)
    ///     >>> # Use a custom sample rate and block size (increases latency)
    ///     >>> config = AudioConfig.optimal(model, sample_rate=48000, block_size=512)
    #[staticmethod]
    #[pyo3(signature = (model, sample_rate=None, block_size=None, variable_block_size=false))]
    fn optimal(
        model: &Bound<'_, Model>,
        sample_rate: Option<u32>,
        block_size: Option<usize>,
        variable_block_size: bool,
    ) -> Self {
        let sample_rate = sample_rate.unwrap_or_else(|| model.borrow().inner.optimal_sample_rate());
        let block_size =
            block_size.unwrap_or_else(|| model.borrow().inner.optimal_block_size(sample_rate));

        Self {
            sample_rate,
            block_size,
            variable_block_size,
        }
    }
}

impl From<&AudioConfig> for aic_sdk::AudioConfig {
    fn from(config: &AudioConfig) -> Self {
        aic_sdk::AudioConfig {
            sample_rate: config.sample_rate,
            block_size: config.block_size,
            variable_block_size: config.variable_block_size,
        }
    }
}

impl From<aic_sdk::AudioConfig> for AudioConfig {
    fn from(config: aic_sdk::AudioConfig) -> Self {
        Self {
            sample_rate: config.sample_rate,
            block_size: config.block_size,
            variable_block_size: config.variable_block_size,
        }
    }
}
