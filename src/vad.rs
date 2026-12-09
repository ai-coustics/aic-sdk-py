use crate::audio_config::AudioConfig;
use crate::model::Model;
use crate::otel_config::OtelConfig;
use crate::to_py_err;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};

/// Configurable parameters for voice activity detection.
#[gen_stub_pyclass_enum]
#[pyclass(module = "aic_sdk", eq, eq_int, from_py_object)]
#[derive(Clone, PartialEq)]
pub enum VadParameter {
    /// Controls how long the VAD continues to detect speech after the audio signal no longer
    /// contains speech.
    ///
    /// This affects the stability of speech detected -> not detected transitions.
    ///
    /// The VAD reports speech detected if the audio signal contained speech in at least 50% of the
    /// blocks processed in the last `speech_hold_duration * 2` seconds.
    ///
    /// For example, if `speech_hold_duration` is set to 0.5 seconds and the VAD stops detecting
    /// speech in the audio signal, the VAD will continue to report speech for 0.5 seconds assuming
    /// the VAD does not detect speech again during that period. If a few blocks of speech are
    /// detected during that period, those blocks will be included in the 50% calculation, which
    /// will extend the speech detection period until the 50% threshold is no longer met.
    ///
    /// Note:
    ///     The VAD returns a value per processed audio block, so this duration is rounded to the
    ///     closest model window length. For example, if the model has a processing window length of
    ///     10 ms, the VAD will round up/down to the closest multiple of 10 ms. Because of this, this
    ///     parameter may return a different value than the one it was last set to.
    ///
    /// Range: 0.0 to 300x model window length (seconds)
    ///
    /// Default: model-specific
    SpeechHoldDuration,
    /// Threshold for detecting speech.
    ///
    /// Vad compares a speech probability with this threshold. EnergyVadContext
    /// compares enhanced-signal energy with `10 ** -sensitivity`; higher values detect quieter
    /// speech.
    ///
    /// Range:
    ///     0.0 to 1.0 for dedicated VAD models; 1.0 to 15.0 for energy VAD.
    ///
    /// Default: model-specific
    Sensitivity,
    /// Controls how long speech needs to be present in the audio signal before the VAD considers it
    /// speech.
    ///
    /// This affects the stability of speech not detected -> detected transitions.
    ///
    /// Note:
    ///     The VAD returns a value per processed audio block, so this duration is rounded to the
    ///     closest model window length. For example, if the model has a processing window length of
    ///     10 ms, the VAD will round up/down to the closest multiple of 10 ms. Because of this, this
    ///     parameter may return a different value than the one it was last set to.
    ///
    /// Range: 0.0 to 1.0 (seconds)
    ///
    /// Default: model-specific
    MinimumSpeechDuration,
}

impl From<VadParameter> for aic_sdk::VadParameter {
    fn from(value: VadParameter) -> Self {
        match value {
            VadParameter::SpeechHoldDuration => aic_sdk::VadParameter::SpeechHoldDuration,
            VadParameter::Sensitivity => aic_sdk::VadParameter::Sensitivity,
            VadParameter::MinimumSpeechDuration => aic_sdk::VadParameter::MinimumSpeechDuration,
        }
    }
}

/// Voice activity detector backed by a dedicated VAD model.
///
/// Feed mono audio to process() and read predictions through get_context(). The audio is not
/// modified; processing only updates the detector's prediction.
///
/// When enhancement and VAD run together, feed the VAD the original input audio, not the
/// enhanced output of Enhancer.process(). Run both on the same block instead of chaining them:
///
///     >>> vad.process(audio)                   # reads the block, does not modify it
///     >>> enhanced = enhancer.process(audio)  # enhances the same original block
///
/// Example:
///     >>> model = Model.from_file("/path/to/vad_model.aicmodel")
///     >>> config = AudioConfig.optimal(model)
///     >>> vad = Vad(model, license_key, config)
///     >>> vad_context = vad.get_context()
///     >>> audio = np.zeros(config.block_size, dtype=np.float32)
///     >>> vad.process(audio)
///     >>> print(vad_context.is_speech_detected())
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk")]
pub struct Vad {
    pub(crate) vad: aic_sdk::Vad<'static>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Vad {
    /// Creates a voice activity detector.
    ///
    /// The model must be a dedicated VAD model, such as vad-ms-2.1-xxs-16khz. Enhancement models
    /// raise ModelTypeUnsupportedError. For an enhancement model, use
    /// Enhancer.get_energy_vad_context().
    ///
    /// If config is provided, the VAD is initialized immediately. Otherwise, call initialize()
    /// before processing audio.
    ///
    /// Args:
    ///     model: A loaded dedicated VAD model
    ///     license_key: License key for the ai-coustics SDK
    ///     config: Optional audio configuration
    ///     otel_config: Optional per-instance OpenTelemetry configuration
    #[new]
    #[pyo3(signature = (model, license_key, config=None, otel_config=None))]
    fn new(
        model: &Bound<'_, Model>,
        license_key: &str,
        config: Option<&AudioConfig>,
        otel_config: Option<&OtelConfig>,
    ) -> PyResult<Self> {
        // Identify as the Python wrapper before any SDK object is created. Must stay first: the
        // `aic_sdk::Vad::new` call below sets the Rust wrapper id; the SDK keeps the first id it
        // is given, so this one wins.
        crate::aic_set_sdk_wrapper_id(3);

        let mut vad = match otel_config {
            Some(otel) => {
                aic_sdk::Vad::with_otel_config(&model.borrow().inner, license_key, &otel.into())
                    .map_err(to_py_err)?
            }
            None => aic_sdk::Vad::new(&model.borrow().inner, license_key).map_err(to_py_err)?,
        };

        if let Some(config) = config {
            vad.initialize(&config.into()).map_err(to_py_err)?;
        }

        Ok(Self { vad })
    }

    /// Configures the VAD for a sample rate and block size.
    ///
    /// This function must be called before processing any audio.
    ///
    /// If initialization fails, the VAD is left uninitialized. A successful
    /// initialization must be completed before processing audio again.
    ///
    /// Successful reinitialization clears the audio buffers, model state, and published predictions.
    /// The configured VAD parameters are retained.
    ///
    /// For the most frequent prediction updates, use AudioConfig.optimal(model).
    ///
    /// Args:
    ///     config: Audio configuration
    ///
    /// Warning:
    ///     This method allocates memory and is not real-time safe.
    fn initialize(&mut self, config: &AudioConfig) -> PyResult<()> {
        self.vad.initialize(&config.into()).map_err(to_py_err)
    }

    /// Returns a context for reading predictions and controlling the VAD.
    ///
    /// Note:
    ///     Do not call this while process() runs on another thread. The returned context
    ///     can be used from any thread, also during processing.
    fn get_context(&self) -> VadContext {
        VadContext {
            inner: self.vad.context(),
        }
    }

    /// Terminates the telemetry session associated with this VAD.
    ///
    /// Once the request has been handled, the VAD is no longer allowed to process audio.
    ///
    /// This method is meant to be used in lifecycle management events.
    /// A telemetry session is automatically stopped when a VAD is destroyed.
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
    /// After termination, processing cannot be restarted. Create a new VAD to process audio again.
    ///
    /// Warning:
    ///     This method is not real-time safe. It may block until the session is terminated.
    ///     Avoid calling it from audio threads.
    fn terminate_session(&mut self, py: Python<'_>) {
        py.detach(|| self.vad.terminate_session())
    }
}

// Separate impl block for NumPy methods because NumPy types do not implement PyStubType.
#[pymethods]
impl Vad {
    // Returns None rather than the audio block: the VAD never modifies its input, so handing
    // back an array would tell the caller nothing they don't already have.
    /// Processes a mono float32 audio block and updates the VAD prediction.
    ///
    /// The input must be a 1D NumPy array of mono float32 samples. Read-only and
    /// strided arrays are supported.
    ///
    /// The input is left unchanged, and the method returns None. Contiguous arrays
    /// are read directly; strided arrays require a contiguous copy.
    ///
    /// The GIL is released during processing. Do not modify the input array from
    /// another thread until this call returns.
    ///
    /// Read the updated prediction through get_context().
    ///
    /// When enhancement and VAD run together, pass the original input audio here, not
    /// the enhanced output of Enhancer.process().
    ///
    /// The block length must match `block_size` from initialization, or if
    /// `variable_block_size` was enabled, must be less than or equal to `block_size`.
    ///
    /// Raises:
    ///     NotInitializedError: If the VAD has not been initialized.
    ///     AudioConfigMismatchError: If the block size does not match the configuration.
    ///     ProcessingNotAllowedError: If authorization or usage reporting fails, or the
    ///         session was terminated.
    ///     InternalError: If an internal SDK error occurred. This is a bug.
    ///         Consider reporting the error to the ai-coustics team.
    pub fn process(
        &mut self,
        audio: numpy::PyReadonlyArray1<'_, f32>,
        py: Python<'_>,
    ) -> PyResult<()> {
        let array = audio.as_array();

        // We release the GIL here so any other Python threads get a chance to run.
        py.detach(|| {
            // `Vad::process` only reads the samples, so a contiguous buffer is handed straight
            // through, avoiding a copy. Only a genuinely strided view needs a normalizing copy.
            if let Some(slice) = array.as_slice() {
                self.vad.process(slice)
            } else {
                let owned = array.as_standard_layout();
                self.vad
                    .process(owned.as_slice().expect("standard layout is contiguous"))
            }
            .map_err(to_py_err)
        })
    }
}

/// Thread-safe control handle for a `Vad`.
///
/// Create one with Vad.get_context().
///
/// Contexts created by the same Vad reference the same detector. They can be used from any
/// thread while audio is being processed elsewhere. A context may outlive its detector,
/// but no new predictions are produced after the detector is destroyed.
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk")]
pub struct VadContext {
    pub(crate) inner: aic_sdk::VadContext,
}

#[gen_stub_pymethods]
#[pymethods]
impl VadContext {
    /// Returns the post-processed VAD prediction.
    ///
    /// The prediction is initially False. It gets updated as audio is processed through the VAD.
    /// Resetting the VAD erases the last prediction and sets the value back to False.
    ///
    /// The prediction lags its input by get_prediction_delay() samples. If the backing Vad stops
    /// being processed, the prediction does not update.
    fn is_speech_detected(&self) -> bool {
        self.inner.is_speech_detected()
    }

    /// Returns the VAD model's raw speech probability without SDK post-processing.
    ///
    /// The prediction is initially 0.0. It gets updated as audio is processed through the VAD.
    /// Resetting the VAD erases the last prediction and sets the value back to 0.0.
    ///
    /// The prediction lags its input by get_prediction_delay() samples. If the backing Vad stops
    /// being processed, the prediction does not update.
    fn raw_vad_probability(&self) -> f32 {
        self.inner.raw_vad_probability()
    }

    /// Modifies a VAD parameter.
    ///
    /// Args:
    ///     parameter: Parameter to modify
    ///     value: New parameter value
    ///
    /// Raises:
    ///     ParameterOutOfRangeError: If the parameter value is out of range.
    fn set_parameter(&self, parameter: VadParameter, value: f32) -> PyResult<()> {
        self.inner
            .set_parameter(parameter.into(), value)
            .map_err(to_py_err)
    }

    /// Retrieves the current value of a VAD parameter.
    fn get_parameter(&self, parameter: VadParameter) -> f32 {
        self.inner.parameter(parameter.into())
    }

    /// Deprecated: Use get_parameter instead.
    #[pyo3(name = "parameter")]
    fn parameter_deprecated(&self, parameter: VadParameter) -> PyResult<f32> {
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
        Ok(self.get_parameter(parameter))
    }

    /// Returns the total VAD prediction delay in samples for the current audio configuration.
    ///
    /// This function provides the complete end-to-end latency of the VAD prediction, which
    /// includes input reblocking, STFT, and model processing delay. Use this value to line up
    /// VAD decisions with the input timeline.
    ///
    /// This delay is not applied to the audio: Vad.process() leaves its input buffer
    /// untouched. The value only describes how far behind its input the published prediction is.
    ///
    /// When enhancement and VAD run together, feed the VAD the original input audio rather than
    /// the enhancer's output. This value is then the prediction's delay relative to that input,
    /// and it is independent of EnhancerContext.get_audio_delay().
    ///
    /// Delay behavior:
    ///     - Before initialization: Returns the base processing delay using the model's
    ///       optimal block size at its native sample rate
    ///     - After initialization: Returns the end-to-end VAD prediction delay at the
    ///       initialized sample rate, including the input-buffering latency of the configured
    ///       block size
    ///
    /// Important:
    ///     After initialization, the delay value is expressed in samples at the sample rate
    ///     configured during Vad.initialize(). To convert to time units:
    ///     delay_ms = (delay_samples * 1000) / sample_rate
    ///
    /// Note:
    ///     Using a block size different from the optimal value returned by
    ///     Model.get_optimal_block_size(), or enabling variable block sizes, can add input-buffering
    ///     latency before a new VAD prediction is published. That latency is included in the
    ///     reported delay.
    ///
    /// Returns:
    ///     The delay in samples.
    fn get_prediction_delay(&self) -> usize {
        self.inner.prediction_delay()
    }

    /// Clears published predictions immediately and requests a stream, model, and
    /// VAD reset before the next processing call.
    ///
    /// Reset does not wait for or cancel an in-flight processing call. That call may
    /// publish pre-reset predictions after reset returns. Ignore those predictions until
    /// a subsequent processing call has handled the reset and completed.
    ///
    /// For a clean stream boundary when interrupting or seeking, stop submitting audio,
    /// wait for in-flight processing to finish, reset, and then resume processing.
    /// The VAD stays initialized and retains its configured settings.
    fn reset(&self) {
        self.inner.reset()
    }

    /// Replaces the bearer token on a running VAD.
    ///
    /// Use this when your license key is a JWT and needs to be refreshed
    /// before it expires. Calling this with a renewed token lets you stay authenticated
    /// without tearing down and recreating the VAD: audio processing continues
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
    fn update_bearer_token(&self, token: &str) -> PyResult<()> {
        self.inner.update_bearer_token(token).map_err(to_py_err)
    }
}
