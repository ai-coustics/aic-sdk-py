use crate::audio_config::AudioConfig;
use crate::model::Model;
use crate::otel_config::OtelConfig;
use crate::to_py_err;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};

/// Configurable parameters for handover detection.
#[gen_stub_pyclass_enum]
#[pyclass(module = "aic_sdk.experimental", eq, eq_int, from_py_object)]
#[derive(Clone, PartialEq)]
pub enum HandoverDetectorParameter {
    /// Probability threshold for handover detection.
    ///
    /// A frame qualifies when its probability is greater than or equal to this value.
    /// Consecutive qualifying frames must reach the model's fixed minimum detection
    /// duration. Further qualifying frames do not produce another detection until
    /// a frame no longer meets the threshold.
    ///
    /// Changes take effect on the next processing call without clearing the accumulated
    /// detection duration.
    ///
    /// Range: 0.0 to 1.0, inclusive. NaN and infinity are not accepted.
    ///
    /// Default: model-specific
    Threshold,
}

impl From<HandoverDetectorParameter> for aic_sdk::experimental::HandoverDetectorParameter {
    fn from(value: HandoverDetectorParameter) -> Self {
        match value {
            HandoverDetectorParameter::Threshold => {
                aic_sdk::experimental::HandoverDetectorParameter::Threshold
            }
        }
    }
}

/// Handover detector backed by a handover model.
///
/// Feed mono audio to process() and read predictions through get_context(). The audio is not
/// modified; processing only updates the detector's prediction.
///
/// Example:
///     >>> from aic_sdk.experimental import HandoverDetector
///     >>> model = Model.from_file("/path/to/handover_detector_model.aicmodel")
///     >>> config = AudioConfig.optimal(model)
///     >>> handover_detector = HandoverDetector(model, license_key, config)
///     >>> handover_detector_context = handover_detector.get_context()
///     >>> audio = np.zeros(config.block_size, dtype=np.float32)
///     >>> handover_detector.process(audio)
///     >>> print(handover_detector_context.is_handover_detected())
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk.experimental")]
pub struct HandoverDetector {
    pub(crate) handover_detector: aic_sdk::experimental::HandoverDetector<'static>,
}

#[gen_stub_pymethods]
#[pymethods]
impl HandoverDetector {
    /// Creates a handover detector.
    ///
    /// The model must be a handover model, such as handover-1.0-s-16khz.
    /// Other model types raise ModelTypeUnsupportedError.
    ///
    /// If config is provided, the handover detector is initialized immediately. Otherwise, call initialize()
    /// before processing audio.
    ///
    /// Args:
    ///     model: A loaded handover model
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
        // `aic_sdk::experimental::HandoverDetector::new` call below sets the Rust wrapper id; the SDK keeps the first id it
        // is given, so this one wins.
        crate::aic_set_sdk_wrapper_id(3);

        let mut handover_detector = match otel_config {
            Some(otel) => aic_sdk::experimental::HandoverDetector::with_otel_config(
                &model.borrow().inner,
                license_key,
                &otel.into(),
            )
            .map_err(to_py_err)?,
            None => {
                aic_sdk::experimental::HandoverDetector::new(&model.borrow().inner, license_key)
                    .map_err(to_py_err)?
            }
        };

        if let Some(config) = config {
            handover_detector
                .initialize(&config.into())
                .map_err(to_py_err)?;
        }

        Ok(Self { handover_detector })
    }

    /// Configures the handover detector for a sample rate and block size.
    ///
    /// This function must be called before processing any audio.
    ///
    /// If initialization fails, the detector is left uninitialized. A successful
    /// initialization must be completed before processing audio again.
    ///
    /// Successful reinitialization clears the audio buffers, model state, and published predictions.
    /// The configured detection threshold is retained.
    ///
    /// For the most frequent prediction updates, use AudioConfig.optimal(model).
    ///
    /// Args:
    ///     config: Audio configuration
    ///
    /// Warning:
    ///     This method allocates memory and is not real-time safe.
    fn initialize(&mut self, config: &AudioConfig) -> PyResult<()> {
        self.handover_detector
            .initialize(&config.into())
            .map_err(to_py_err)
    }

    /// Returns a context for reading predictions and controlling the handover detector.
    ///
    /// Note:
    ///     Do not call this while process() runs on another thread. The returned context
    ///     can be used from any thread, also during processing.
    fn get_context(&self) -> HandoverDetectorContext {
        HandoverDetectorContext {
            inner: self.handover_detector.context(),
        }
    }

    /// Terminates the telemetry session associated with this handover detector.
    ///
    /// Once the request has been handled, the handover detector is no longer allowed to process audio.
    ///
    /// This method is meant to be used in lifecycle management events.
    /// A telemetry session is automatically stopped when a handover detector is destroyed.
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
    /// After termination, processing cannot be restarted. Create a new handover detector to process audio again.
    ///
    /// Warning:
    ///     This method is not real-time safe. It may block until the session is terminated.
    ///     Avoid calling it from audio threads.
    fn terminate_session(&mut self, py: Python<'_>) {
        py.detach(|| self.handover_detector.terminate_session())
    }
}

// Separate impl block for NumPy methods because NumPy types do not implement PyStubType.
#[pymethods]
impl HandoverDetector {
    // Returns None rather than the audio block: the handover detector never modifies its input, so handing
    // back an array would tell the caller nothing they don't already have.
    /// Processes mono float32 audio without modifying it.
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
    /// Read the result through get_context().
    ///
    /// The block length must match `block_size` from initialization, or if
    /// `variable_block_size` was enabled, must be less than or equal to `block_size`.
    ///
    /// Raises:
    ///     NotInitializedError: If the detector has not been initialized.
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
            // `HandoverDetector::process` only reads the samples, so a contiguous buffer is handed straight
            // through, avoiding a copy. Only a genuinely strided view needs a normalizing copy.
            if let Some(slice) = array.as_slice() {
                self.handover_detector.process(slice)
            } else {
                let owned = array.as_standard_layout();
                self.handover_detector
                    .process(owned.as_slice().expect("standard layout is contiguous"))
            }
            .map_err(to_py_err)
        })
    }
}

/// Thread-safe control handle for a `HandoverDetector`.
///
/// Create one with HandoverDetector.get_context().
///
/// Contexts created by the same HandoverDetector reference the same detector. They can be used from any
/// thread while audio is being processed elsewhere. A context may outlive its detector,
/// but no new predictions are produced after the detector is destroyed.
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk.experimental")]
pub struct HandoverDetectorContext {
    pub(crate) inner: aic_sdk::experimental::HandoverDetectorContext,
}

#[gen_stub_pymethods]
#[pymethods]
impl HandoverDetectorContext {
    /// Reports and consumes any pending handover detection.
    ///
    /// Detections remain pending across processing calls until read or reset. Multiple
    /// detections before a read produce one True result. Reading atomically clears
    /// the pending detection, including for other contexts sharing this detector.
    /// The initial value is False. Resetting or reinitializing the detector clears detected events.
    ///
    /// If the backing detector stops being processed or is destroyed, the context stops
    /// receiving new predictions. Any pending detection remains available until read or reset.
    ///
    /// The prediction lags its input by get_prediction_delay() samples. The model's
    /// minimum detection duration adds a further wait before detection.
    /// A True result indicates at least one event occurred, without an event count or timestamp.
    fn is_handover_detected(&self) -> bool {
        self.inner.is_handover_detected()
    }

    /// Returns the last completed model frame's raw handover probability.
    ///
    /// The prediction is initially 0.0. It is updated as audio is processed through
    /// HandoverDetector.process(). Resetting or reinitializing the detector clears the prediction.
    /// Calls completing no model frames leave it unchanged.
    ///
    /// In contrast to is_handover_detected(), this value is the model's direct prediction,
    /// without thresholding or duration checks. It is not averaged or clamped.
    /// A low value can accompany a True detection result if a frame in this or an earlier
    /// processing call detected a handover.
    ///
    /// The prediction lags its input by get_prediction_delay() samples; the minimum
    /// detection duration does not affect the raw probability.
    ///
    /// If the backing detector stops being processed or is destroyed, the context stops
    /// receiving new predictions. Its last prediction remains available until reset.
    fn raw_handover_probability(&self) -> f32 {
        self.inner.raw_handover_probability()
    }

    /// Modifies a handover detector parameter.
    ///
    /// Args:
    ///     parameter: Parameter to modify
    ///     value: New parameter value
    ///
    /// Raises:
    ///     ParameterOutOfRangeError: If the parameter value is out of range.
    fn set_parameter(&self, parameter: HandoverDetectorParameter, value: f32) -> PyResult<()> {
        self.inner
            .set_parameter(parameter.into(), value)
            .map_err(to_py_err)
    }

    /// Retrieves the current value of a handover detector parameter.
    fn get_parameter(&self, parameter: HandoverDetectorParameter) -> f32 {
        self.inner.parameter(parameter.into())
    }

    /// Returns the handover prediction delay in samples for the current audio configuration.
    ///
    /// This value includes input reblocking, STFT, and model lookahead. The model's
    /// minimum detection duration additionally affects decision timing and is not
    /// included in this value. The detection result combines all events in a processing
    /// call and does not provide an exact event timestamp within the block.
    ///
    /// This delay is not applied to the audio: HandoverDetector.process() leaves
    /// its input buffer untouched.
    ///
    /// Delay behavior:
    ///     - Before initialization: Returns the base processing delay using the model's
    ///       optimal block size at its native sample rate
    ///     - After initialization: Returns the prediction delay at the initialized
    ///       sample rate, including input-buffering latency for the configured block size
    ///
    /// Important:
    ///     After initialization, the delay value is expressed in samples at the sample rate
    ///     configured during HandoverDetector.initialize(). To convert to time units:
    ///     delay_ms = (delay_samples * 1000) / sample_rate
    ///
    /// Note:
    ///     Using a block size different from the optimal value returned by
    ///     Model.get_optimal_block_size(), or enabling variable block sizes, can add
    ///     input-buffering latency before a new prediction is published. That latency is
    ///     included in the reported delay.
    ///
    /// Returns:
    ///     The delay in samples.
    fn get_prediction_delay(&self) -> usize {
        self.inner.prediction_delay()
    }

    /// Clears published predictions immediately and requests a stream, model, and
    /// detector reset before the next processing call.
    ///
    /// Reset does not wait for or cancel an in-flight processing call. That call may
    /// publish pre-reset predictions after reset returns. Ignore those predictions until
    /// a subsequent processing call has handled the reset and completed.
    ///
    /// For a clean stream boundary when interrupting or seeking, stop submitting audio,
    /// wait for in-flight processing to finish, reset, and then resume processing.
    /// The handover detector stays initialized and retains its configured settings.
    fn reset(&self) {
        self.inner.reset()
    }

    /// Replaces the bearer token on a running handover detector.
    ///
    /// Use this when your license key is a JWT and needs to be refreshed
    /// before it expires. Calling this with a renewed token lets you stay authenticated
    /// without tearing down and recreating the handover detector: audio processing continues
    /// uninterrupted, the context handle stays valid, and the new token is used for all
    /// subsequent authentication against the ai-coustics backend.
    ///
    /// In-place updates are only supported when both the originally configured key and the
    /// new token are JWTs. Other license types cannot be swapped in this way.
    ///
    /// On any error the call is a no-op: the previously active token stays in use and
    /// the telemetry session is unaffected (no backoff, no interruption to processing).
    ///
    /// On success the swap is applied immediately and is **not** gated on backend
    /// acceptance. The token is validated locally for format only; if the backend later
    /// rejects it (e.g. expired or revoked), the SDK retries it under backoff rather than
    /// rolling back to the prior token, and audio processing is eventually disabled if no
    /// accepted token arrives in time. Supplying a known-good token via this call during
    /// that window recovers the session.
    ///
    /// Safe to call concurrently with HandoverDetector.process() on the originating handover detector.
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
