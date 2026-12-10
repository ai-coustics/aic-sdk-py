use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};

use crate::audio_config::AudioConfig;
use crate::energy_vad::EnergyVadContext;
use crate::model::Model;
use crate::otel_config::OtelConfig;
use crate::to_py_err;

/// Configurable parameters for audio enhancement.
#[gen_stub_pyclass_enum]
#[pyclass(module = "aic_sdk", eq, eq_int, from_py_object)]
#[derive(Clone, PartialEq)]
pub enum EnhancerParameter {
    /// Controls whether audio processing is bypassed while preserving algorithmic delay.
    ///
    /// When enabled, the input audio passes through unmodified, but the output is still
    /// delayed by the same amount as during normal processing. This ensures seamless
    /// transitions when toggling enhancement on/off without audible clicks or timing shifts.
    ///
    /// Range: 0.0 to 1.0
    ///     - 0.0: Enhancement active (normal processing)
    ///     - 1.0: Bypass enabled (latency-compensated passthrough)
    ///
    /// Default: 0.0
    Bypass,
    /// A tunable parameter to optimize for specific STT engines, deployment environments,
    /// and user experience requirements.
    ///
    /// The exact behavior depends on the active model:
    /// - **Quail Models:** Controls how aggressively the model suppresses noise. When used
    ///   with Quail Voice Focus, it also suppresses background and competing speech.
    /// - **Rook Models:** Controls the mixback and therefore the intensity of the
    ///   enhancement.
    ///
    /// **Range:** 0.0 to 1.0
    EnhancementLevel,
    /// Compensates for perceived volume reduction after noise removal.
    ///
    /// .. deprecated::
    ///     This parameter has no effect and will be removed in a future version.
    ///
    /// Range: 0.1 to 4.0 (linear amplitude multiplier)
    ///     - 0.1: Significant volume reduction (-20 dB)
    ///     - 1.0: No gain change (0 dB, default)
    ///     - 2.0: Double amplitude (+6 dB)
    ///     - 4.0: Maximum boost (+12 dB)
    ///
    /// Formula: Gain (dB) = 20 × log₁₀(value)
    ///
    /// Default: 1.0
    VoiceGain,
}

impl From<EnhancerParameter> for aic_sdk::EnhancerParameter {
    fn from(val: EnhancerParameter) -> Self {
        match val {
            EnhancerParameter::Bypass => aic_sdk::EnhancerParameter::Bypass,
            EnhancerParameter::EnhancementLevel => aic_sdk::EnhancerParameter::EnhancementLevel,
            EnhancerParameter::VoiceGain => panic!("VoiceGain is deprecated"),
        }
    }
}

/// Thread-safe control handle for an `Enhancer`.
///
/// Create one with Enhancer.get_context().
///
/// All contexts created from an enhancer share its state.
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk")]
pub struct EnhancerContext {
    pub(crate) inner: aic_sdk::EnhancerContext,
}

#[gen_stub_pymethods]
#[pymethods]
impl EnhancerContext {
    /// Requests a reset of internal processing state and buffers before the next processing call.
    /// Any associated energy VAD is also reset when the request is handled.
    ///
    /// Reset does not wait for or cancel an in-flight processing call. That call may still
    /// produce audio and predictions from before the reset. Discard its results when
    /// interrupting or seeking the stream.
    ///
    /// For a clean stream boundary, stop submitting audio, wait for in-flight processing
    /// to finish, reset, discard any queued output, and then resume processing.
    /// The enhancer stays initialized and retains its configured settings.
    ///
    /// Thread Safety:
    ///     Can be called from any thread, including during processing.
    ///
    /// Real-time Safety:
    ///     The underlying SDK reset is real-time safe. The Python call has no real-time guarantee.
    ///
    /// Example:
    ///     >>> enhancer_context.reset()
    fn reset(&self) {
        self.inner.reset()
    }

    /// Modifies an enhancer parameter.
    ///
    /// All parameters can be changed during audio processing.
    /// This function can be called from any thread.
    ///
    /// Args:
    ///     parameter: Parameter to modify
    ///     value: New parameter value. See parameter documentation for ranges
    ///
    /// Raises:
    ///     ParameterOutOfRangeError: If the parameter value is out of range.
    ///
    /// Example:
    ///     >>> enhancer_context.set_parameter(EnhancerParameter.EnhancementLevel, 0.8)
    fn set_parameter(&self, parameter: EnhancerParameter, value: f32) -> PyResult<()> {
        // guard for deprecated parameters
        if parameter == EnhancerParameter::VoiceGain {
            Python::attach(|py| {
                let warnings = py.import("warnings")?;
                warnings.call_method1(
                    "warn",
                    (
                        "EnhancerParameter.VoiceGain is deprecated and has no effect",
                        py.import("builtins")?.getattr("DeprecationWarning")?,
                    ),
                )?;
                Ok::<_, PyErr>(())
            })?;
            return Ok(());
        }
        self.inner
            .set_parameter(parameter.into(), value)
            .map_err(to_py_err)
    }

    /// Retrieves the current value of a parameter.
    ///
    /// This function can be called from any thread.
    ///
    /// Args:
    ///     parameter: Parameter to query
    ///
    /// Returns:
    ///     The current parameter value.
    ///
    /// Example:
    ///     >>> level = enhancer_context.get_parameter(EnhancerParameter.EnhancementLevel)
    ///     >>> print(f"Current enhancement level: {level}")
    fn get_parameter(&self, parameter: EnhancerParameter) -> PyResult<f32> {
        // guard for deprecated parameters
        if parameter == EnhancerParameter::VoiceGain {
            Python::attach(|py| {
                let warnings = py.import("warnings")?;
                warnings.call_method1(
                    "warn",
                    (
                        "EnhancerParameter.VoiceGain is deprecated and has no effect",
                        py.import("builtins")?.getattr("DeprecationWarning")?,
                    ),
                )?;
                Ok::<_, PyErr>(())
            })?;
            return Ok(1.0); // former default value of voice gain
        }
        Ok(self.inner.parameter(parameter.into()))
    }

    /// Deprecated: Use get_parameter instead
    #[pyo3(name = "parameter")]
    fn parameter_deprecated(&self, parameter: EnhancerParameter) -> PyResult<f32> {
        Python::attach(|py| {
            let warnings = py.import("warnings")?;
            warnings.call_method1(
                "warn",
                (
                    "parameter() is deprecated, use get_parameter() instead",
                    py.import("builtins")?.getattr("DeprecationWarning")?,
                ),
            )?;
            Ok::<(), PyErr>(())
        })?;
        self.get_parameter(parameter)
    }

    /// Returns the delay applied to the audio in samples for the current audio configuration.
    ///
    /// This value includes algorithmic processing delay and internal audio buffering.
    /// The processed audio leaves Enhancer.process() this many samples behind its input.
    /// It does not include execution time or application scheduling delays.
    /// Use this value to synchronize enhanced audio with other streams or to implement
    /// delay compensation in the application.
    ///
    /// It does not include VAD delay; use VadContext.get_prediction_delay() for a separate VAD.
    ///
    /// Delay behavior:
    ///     - Before initialization: Returns the base processing delay using the model's
    ///       optimal block size at its native sample rate
    ///     - After initialization: Returns the actual delay for the configured audio format,
    ///       including any additional buffering introduced by a non-optimal block size
    ///
    /// Important:
    ///     After initialization, the delay value is expressed in samples at the sample rate
    ///     configured during Enhancer.initialize(). To convert to time units:
    ///     delay_ms = (delay_samples * 1000) / sample_rate
    ///
    /// Note:
    ///     Using a block size different from the optimal value returned by
    ///     Model.get_optimal_block_size() will increase the delay beyond the enhancer's base latency.
    ///
    /// Returns:
    ///     The delay in samples.
    ///
    /// Example:
    ///     >>> delay = enhancer_context.get_audio_delay()
    ///     >>> print(f"Audio delay: {delay} samples")
    fn get_audio_delay(&self) -> usize {
        self.inner.audio_delay()
    }

    /// Replaces the bearer token on a running enhancer.
    ///
    /// Use this when your license key is a JWT and needs to be refreshed
    /// before it expires. Calling this with a renewed token lets you stay authenticated
    /// without tearing down and recreating the enhancer: audio processing continues
    /// uninterrupted, the context handle stays valid, and the new token is used for all
    /// subsequent authentication against the ai-coustics backend.
    ///
    /// In-place updates are only supported when both the originally configured key and the
    /// new token are JWTs. Other license types cannot be swapped in this way.
    ///
    /// On any error the call is a no-op: the previously active token stays in use and the
    /// telemetry session is unaffected (no backoff, no interruption to processing).
    ///
    /// On success the swap is applied immediately and is **not** gated on backend
    /// acceptance. The token is validated locally for format only; if the backend later
    /// rejects it (e.g. expired or revoked), the SDK retries it under backoff rather than
    /// rolling back to the prior token, and audio processing is eventually disabled if no
    /// accepted token arrives in time. Supplying a known-good token via this call during
    /// that window recovers the session.
    ///
    /// Args:
    ///     token: The new JWT to install.
    ///
    /// Raises:
    ///     TokenUnsupportedError: If either the original or new token is not a JWT.
    ///     LicenseFormatInvalidError: If the token could not be parsed, or contains null bytes.
    ///
    /// Warning:
    ///     This method is not real-time safe. It locks a mutex and allocates memory.
    ///     Avoid calling it from audio threads.
    ///
    /// Example:
    ///     >>> enhancer_context.update_bearer_token(renewed_jwt)
    fn update_bearer_token(&self, py: Python<'_>, token: &str) -> PyResult<()> {
        py.detach(|| self.inner.update_bearer_token(token))
            .map_err(to_py_err)
    }
}

/// High-level wrapper for the ai-coustics audio enhancer.
///
/// An enhancer is created from an enhancement or bypass model. For voice activity detection,
/// create a Vad from a VAD model instead.
///
/// Example:
///     >>> model = Model.from_file("/path/to/model.aicmodel")
///     >>> enhancer = Enhancer(model, license_key)
///     >>> config = AudioConfig.optimal(model)
///     >>> enhancer.initialize(config)
///     >>> audio = np.zeros(config.block_size, dtype=np.float32)
///     >>> enhanced = enhancer.process(audio)
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk")]
pub struct Enhancer {
    pub(crate) enhancer: aic_sdk::Enhancer<'static>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Enhancer {
    /// Creates a new audio enhancer instance.
    ///
    /// Multiple enhancers can be created to process different audio streams simultaneously
    /// or to switch between different enhancement algorithms during runtime.
    ///
    /// If a config is provided, the enhancer will be initialized immediately.
    /// Otherwise, you must call initialize() before processing audio.
    ///
    /// Args:
    ///     model: The loaded enhancement or bypass model instance
    ///     license_key: License key for the ai-coustics SDK
    ///         (generate your key at <https://developers.ai-coustics.com/>)
    ///     config: Optional audio processing configuration. If provided, the enhancer
    ///         will be initialized immediately with this configuration.
    ///     otel_config: Optional per-instance OpenTelemetry configuration.
    ///
    /// Raises:
    ///     LicenseFormatInvalidError: If the license key format is incorrect.
    ///     LicenseVersionUnsupportedError: If the license version is not compatible with the SDK version.
    ///     LicenseExpiredError: If the license key has expired.
    ///     ModelTypeUnsupportedError: If the model is not an enhancement or bypass model.
    ///     AudioConfigUnsupportedError: If config is provided and the audio configuration is unsupported.
    ///
    /// Example:
    ///     >>> # Create enhancer without initialization
    ///     >>> enhancer = Enhancer(model, license_key)
    ///     >>> enhancer.initialize(config)
    ///
    ///     >>> # Or create and initialize in one step
    ///     >>> config = AudioConfig.optimal(model)
    ///     >>> enhancer = Enhancer(model, license_key, config)
    #[new]
    #[pyo3(signature = (model, license_key, config=None, otel_config=None))]
    pub fn new(
        model: &Bound<'_, Model>,
        license_key: &str,
        config: Option<&AudioConfig>,
        otel_config: Option<&OtelConfig>,
    ) -> PyResult<Self> {
        // Identify as the Python wrapper before any SDK object is created. Must stay first: the
        // `aic_sdk::Enhancer::new` call below sets the Rust wrapper id; the SDK keeps the first
        // id it is given, so this one wins.
        crate::aic_set_sdk_wrapper_id(3);

        let mut enhancer = match otel_config {
            Some(otel) => aic_sdk::Enhancer::with_otel_config(
                &model.borrow().inner,
                license_key,
                &otel.into(),
            )
            .map_err(to_py_err)?,
            None => {
                aic_sdk::Enhancer::new(&model.borrow().inner, license_key).map_err(to_py_err)?
            }
        };

        if let Some(config) = config {
            enhancer.initialize(&config.into()).map_err(to_py_err)?;
        }

        Ok(Enhancer { enhancer })
    }

    /// Configures the enhancer for specific audio settings.
    ///
    /// This function must be called before processing any audio.
    ///
    /// If initialization fails, the enhancer is left uninitialized. A successful
    /// initialization must be completed before processing audio again.
    ///
    /// Successful reinitialization clears buffered audio and processing history,
    /// including energy VAD predictions. The configured enhancement settings are retained.
    ///
    /// For the lowest delay use the sample rate and block size returned by
    /// Model.get_optimal_sample_rate() and Model.get_optimal_block_size().
    ///
    /// Args:
    ///     config: Audio processing configuration
    ///
    /// Raises:
    ///     AudioConfigUnsupportedError: If the audio configuration is unsupported.
    ///
    /// Warning:
    ///     Do not call from audio processing threads as this allocates memory.
    ///
    /// Example:
    ///     >>> config = AudioConfig.optimal(model)
    ///     >>> enhancer.initialize(config)
    pub fn initialize(&mut self, config: &AudioConfig) -> PyResult<()> {
        self.enhancer
            .initialize(&config.into())
            .map_err(to_py_err)?;
        Ok(())
    }

    /// Creates an EnhancerContext instance.
    ///
    /// This can be used to control all parameters and other settings of the enhancer.
    ///
    /// Returns:
    ///     A new EnhancerContext instance.
    ///
    /// Note:
    ///     Do not call this while process() runs on another thread. The returned context
    ///     can be used from any thread, also during processing.
    ///
    /// Example:
    ///     >>> enhancer_context = enhancer.get_context()
    pub fn get_context(&self) -> EnhancerContext {
        EnhancerContext {
            inner: self.enhancer.context(),
        }
    }

    /// Creates a context for energy-based speech detection.
    ///
    /// The detector uses the enhanced signal before output mixing and updates when process()
    /// consumes audio. All contexts from this enhancer share one detector.
    ///
    /// Creating a context keeps inference active even when processing is bypassed or the
    /// enhancement level is zero. It remains active for the enhancer's lifetime, even if every
    /// energy VAD context is destroyed.
    ///
    /// Returns:
    ///     An EnergyVadContext.
    ///
    /// Warning:
    ///     This allocates memory; do not call from audio processing threads.
    ///
    /// Note:
    ///     Do not call this while process() runs on another thread. The returned context
    ///     can be used from any thread, also during processing.
    ///
    /// Example:
    ///     >>> vad_ctx = enhancer.get_energy_vad_context()
    pub fn get_energy_vad_context(&self) -> EnergyVadContext {
        EnergyVadContext {
            inner: self.enhancer.energy_vad_context(),
        }
    }

    /// Terminates the telemetry session associated with this enhancer.
    ///
    /// Once the request has been handled, the enhancer is no longer allowed to
    /// process audio.
    ///
    /// This method is meant to be used in lifecycle management events.
    /// A telemetry session is automatically stopped when an enhancer is destroyed.
    ///
    /// Python's automatic memory management may delay object deallocation, for example
    /// until the garbage collector runs. Use this method to terminate the session
    /// explicitly without waiting for deallocation.
    ///
    /// This method blocks until the telemetry session is terminated, unless another
    /// session is still alive. In that case, this method returns early and termination
    /// happens asynchronously. The wait depends on all active SDK telemetry sessions,
    /// including sessions belonging to other processor types.
    ///
    /// After termination, processing cannot be restarted. Create a new enhancer to process audio again.
    ///
    /// Warning:
    ///     This method is not real-time safe. It may block until the session is terminated.
    ///     Avoid calling it from audio threads.
    fn terminate_session(&mut self, py: Python<'_>) {
        py.detach(|| self.enhancer.terminate_session())
    }
}

// Separate impl block for numpy methods — numpy types don't implement PyStubType,
// so its method stubs and matching docstrings are supplied by stub-gen/src/main.rs.
#[pymethods]
impl Enhancer {
    /// Enhances a mono float32 audio block and returns the processed block.
    ///
    /// The input must be a 1D NumPy array of mono float32 samples. Read-only and
    /// strided arrays are supported.
    ///
    /// The input is copied and left unchanged. On success, the method returns a new
    /// 1D float32 array with the same length. On failure, it raises an exception
    /// instead of returning an audio block.
    ///
    /// The GIL is released during processing. Do not modify the input array from
    /// another thread until this call returns.
    ///
    /// The block length must match `block_size` from initialization, or if
    /// `variable_block_size` was enabled, must be less than or equal to `block_size`.
    ///
    /// Raises:
    ///     NotInitializedError: If the enhancer has not been initialized.
    ///     AudioConfigMismatchError: If the block size does not match the configuration.
    ///     ProcessingNotAllowedError: If authorization or usage reporting fails, or the
    ///         session was terminated.
    ///     InternalError: If an internal SDK error occurred. This is a bug.
    ///         Consider reporting the error to the ai-coustics team.
    pub fn process<'py>(
        &mut self,
        audio: numpy::PyReadonlyArray1<'py, f32>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f32>>> {
        let mut array = audio.as_array().as_standard_layout().into_owned();

        // We release the GIL here so any other Python threads get a chance to run
        py.detach(|| {
            self.enhancer
                .process(array.as_slice_mut().expect("standard layout is contiguous"))
                .map_err(to_py_err)
        })?;

        // Move the owned, already-processed array into a numpy array without copying.
        use numpy::IntoPyArray;
        Ok(array.into_pyarray(py))
    }
}
