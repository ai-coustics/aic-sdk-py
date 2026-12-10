use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use crate::audio_config::AudioConfig;
use crate::model::Model;
use crate::to_py_err;

/// The result of analyzing an audio signal with an Analyzer.
///
/// Scores are in the range 0.0 to 1.0. For all fields except speaker_loudness, lower values
/// indicate less problematic audio.
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk", get_all, from_py_object)]
#[derive(Clone)]
pub struct AnalysisResult {
    /// Headline audio score.
    ///
    /// Predicts likelihood of failure of downstream models including speech-to-text,
    /// voice activity detection or turn-taking or speech-to-speech models.
    /// Lower indicates less problematic audio.
    ///
    /// Range: 0.0 to 1.0
    pub risk_score: f32,
    /// Measure of speaker distance and reverberance.
    /// Lower indicates less problematic audio.
    ///
    /// Range: 0.0 to 1.0
    pub speaker_reverb: f32,
    /// Measure of speaker loudness.
    ///
    /// Range: 0.0 to 1.0
    pub speaker_loudness: f32,
    /// Measure of interfering speech from sources other than the main speaker.
    /// Lower indicates less problematic audio.
    ///
    /// Range: 0.0 to 1.0
    pub interfering_speech: f32,
    /// Measure of ambient or environmental noise.
    /// Lower indicates less problematic audio.
    ///
    /// Range: 0.0 to 1.0
    pub noise: f32,
    /// Measure of artifacts introduced by lossy speech codecs,
    /// e.g. from a low bitrate or a narrowband codec.
    /// Lower indicates less problematic audio.
    ///
    /// Range: 0.0 to 1.0
    pub codec_degradation: f32,
    /// Measure of audio dropouts or discontinuities in the stream,
    /// e.g. from packet loss, frame erasure, jitter or CPU overload.
    /// Lower indicates less problematic audio.
    ///
    /// Range: 0.0 to 1.0
    pub packet_loss: f32,
}

#[gen_stub_pymethods]
#[pymethods]
impl AnalysisResult {
    fn __repr__(&self) -> String {
        format!(
            "AnalysisResult(risk_score={}, speaker_reverb={}, speaker_loudness={}, \
             interfering_speech={}, noise={}, codec_degradation={}, packet_loss={})",
            self.risk_score,
            self.speaker_reverb,
            self.speaker_loudness,
            self.interfering_speech,
            self.noise,
            self.codec_degradation,
            self.packet_loss,
        )
    }
}

impl From<aic_sdk::AnalysisResult> for AnalysisResult {
    fn from(value: aic_sdk::AnalysisResult) -> Self {
        Self {
            risk_score: value.risk_score,
            speaker_reverb: value.speaker_reverb,
            speaker_loudness: value.speaker_loudness,
            interfering_speech: value.interfering_speech,
            noise: value.noise,
            codec_degradation: value.codec_degradation,
            packet_loss: value.packet_loss,
        }
    }
}

/// Creates a Collector/Analyzer pair for non-real-time analysis.
///
/// The collector buffers audio chunks for later analysis. The analyzer is designed to be
/// run separately, since analysis models are computationally expensive and cannot run in
/// the audio thread. The analyzer has access to the audio buffered by the collector and
/// can access it safely across threads.
///
/// Python calls may allocate memory or wait for the GIL and are not guaranteed to be
/// real-time safe.
///
/// The collector retains a span of audio determined by the analysis model. As more samples
/// get collected, old audio is discarded.
///
/// Args:
///     model: The loaded analysis model.
///     license_key: License key for the ai-coustics SDK
///         (generate your key at <https://developers.ai-coustics.com/>)
///
/// Returns:
///     A tuple of (Collector, Analyzer).
///
/// Raises:
///     LicenseFormatInvalidError: If the license key format is incorrect.
///     LicenseVersionUnsupportedError: If the license version is not compatible with the SDK version.
///     LicenseExpiredError: If the license key has expired.
///     ModelTypeUnsupportedError: If the model is not an analysis model.
///
/// Example:
///     >>> collector, analyzer = aic.analyzer_pair(model, license_key)
///     >>> config = aic.AudioConfig.optimal(model)
///     >>> collector.initialize(config)
#[gen_stub_pyfunction(module = "aic_sdk")]
#[pyfunction]
pub fn analyzer_pair(
    model: &Bound<'_, Model>,
    license_key: &str,
) -> PyResult<(Collector, Analyzer)> {
    // Identify as the Python wrapper before any SDK object is created. Must stay first: the
    // `aic_sdk::analyzer_pair` call below sets the Rust wrapper id; the SDK keeps the first id it
    // is given, so this one wins.
    crate::aic_set_sdk_wrapper_id(3);

    let (collector, analyzer) =
        aic_sdk::analyzer_pair(&model.borrow().inner, license_key).map_err(to_py_err)?;

    Ok((Collector { inner: collector }, Analyzer { inner: analyzer }))
}

/// Buffers audio for later analysis.
///
/// The collector buffers audio chunks for the Analyzer to analyze later.
/// Python calls may allocate memory or wait for the GIL and are not guaranteed to be
/// real-time safe.
///
/// Created via analyzer_pair().
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk")]
pub struct Collector {
    pub(crate) inner: aic_sdk::Collector,
}

#[gen_stub_pymethods]
#[pymethods]
impl Collector {
    /// Configures the collector for specific audio settings.
    ///
    /// This function must be called before buffering any audio.
    ///
    /// If initialization fails, the collector is left uninitialized. A successful
    /// initialization must be completed before buffering audio again.
    ///
    /// Successful reinitialization clears buffered audio and collected history.
    ///
    /// Using the sample rate and block size returned by Model.get_optimal_sample_rate()
    /// and Model.get_optimal_block_size() avoids internal resampling and rebuffering.
    ///
    /// Args:
    ///     config: Audio buffering configuration
    ///
    /// Raises:
    ///     AudioConfigUnsupportedError: If the audio configuration is unsupported.
    ///
    /// Warning:
    ///     Do not call from audio processing threads as this allocates memory.
    ///
    /// Example:
    ///     >>> config = aic.AudioConfig.optimal(model)
    ///     >>> collector.initialize(config)
    fn initialize(&mut self, config: &AudioConfig) -> PyResult<()> {
        self.inner.initialize(&config.into()).map_err(to_py_err)
    }
}

// Separate impl block for numpy methods — numpy types don't implement PyStubType,
// so its method stubs and matching docstrings are supplied by stub-gen/src/main.rs.
#[pymethods]
impl Collector {
    /// Buffers audio for later analysis.
    ///
    /// The input must be a 1D NumPy array of mono float32 samples. Read-only and
    /// strided arrays are supported.
    ///
    /// The input is left unchanged, and the method returns None. Contiguous arrays
    /// are read directly; strided arrays require a contiguous copy.
    ///
    /// The GIL is released during buffering. Do not modify the input array from
    /// another thread until this call returns.
    ///
    /// The block length must match `block_size` from initialization, or if
    /// `variable_block_size` was enabled, must be less than or equal to `block_size`.
    ///
    /// Args:
    ///     buffer: 1D NumPy array of mono float32 samples to be buffered.
    ///
    /// Raises:
    ///     NotInitializedError: If the collector has not been initialized.
    ///     AudioConfigMismatchError: If the buffer shape doesn't match the configured audio settings.
    ///
    /// Example:
    ///     >>> audio = np.zeros(config.block_size, dtype=np.float32)
    ///     >>> collector.buffer(audio)
    pub fn buffer<'py>(
        &mut self,
        buffer: numpy::PyReadonlyArray1<'py, f32>,
        py: Python<'py>,
    ) -> PyResult<()> {
        let array = buffer.as_array();

        // We release the GIL here so any other Python threads get a chance to run.
        py.detach(|| {
            // Hand the buffer straight through when it's already contiguous, avoiding a copy.
            // Only a genuinely strided view needs a normalizing copy.
            if let Some(slice) = array.as_slice() {
                self.inner.buffer(slice)
            } else {
                let owned = array.as_standard_layout();
                self.inner
                    .buffer(owned.as_slice().expect("standard layout is contiguous"))
            }
            .map_err(to_py_err)
        })
    }
}

/// Runs an analysis model over the audio buffered by a Collector.
///
/// The analyzer is designed to be run in a non-audio thread. Analysis models are computationally
/// expensive and cannot run in the audio thread. The analyzer has access to the audio buffered by
/// the collector and can access it safely across threads.
///
/// Created via analyzer_pair().
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk")]
pub struct Analyzer {
    pub(crate) inner: aic_sdk::Analyzer<'static>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Analyzer {
    /// Clears all internal state and buffers.
    ///
    /// Call this when the audio stream is interrupted or when seeking to prevent mispredictions
    /// from previous audio content. This operates on both the analyzer and its collector. The
    /// collector stays initialized to the configured settings.
    ///
    /// Real-time Safety:
    ///     The underlying SDK reset is real-time safe. The Python call has no real-time guarantee.
    ///
    /// Example:
    ///     >>> analyzer.reset()
    fn reset(&self) {
        self.inner.reset()
    }

    /// Analyzes the buffered signal.
    ///
    /// The analyzer runs a forward-pass of the analysis model with a fixed length of audio,
    /// determined by the model. If this function is called before the collector has buffered
    /// that length of audio, the analyzer runs the analysis with silence (zeros) in the tail of
    /// the input.
    ///
    /// Returns:
    ///     An AnalysisResult.
    ///
    /// Note:
    ///     This function is not real-time safe. Avoid calling it from audio threads.
    ///
    /// Example:
    ///     >>> result = analyzer.analyze_buffered()
    ///     >>> print(result.risk_score)
    fn analyze_buffered(&mut self, py: Python<'_>) -> PyResult<AnalysisResult> {
        let result = py.detach(|| self.inner.analyze_buffered().map_err(to_py_err))?;
        Ok(result.into())
    }

    /// Terminates the telemetry session associated with this analyzer.
    ///
    /// Once the request has been handled, the analyzer is no longer allowed to
    /// analyze buffered audio.
    ///
    /// This method is meant to be used in lifecycle management events.
    /// A telemetry session is automatically stopped when an analyzer is destroyed.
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
    /// After termination, analysis cannot be restarted. Create a new analyzer to analyze audio again.
    ///
    /// Warning:
    ///     This method is not real-time safe. It may block until the session is terminated.
    ///     Avoid calling it from audio threads.
    fn terminate_session(&mut self, py: Python<'_>) {
        py.detach(|| self.inner.terminate_session())
    }

    /// Replaces the bearer token on a running analyzer.
    ///
    /// Use this when your license key is a JWT and needs to be refreshed
    /// before it expires. Calling this with a renewed token lets you stay authenticated
    /// without tearing down and recreating the analyzer: the analyzer handle stays valid,
    /// buffered audio remains available, and the new token is used for all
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
    /// rolling back to the prior token, and analysis calls may be rejected if no
    /// accepted token arrives in time. Supplying a known-good token via this call
    /// during that window recovers the session.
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
    ///     >>> analyzer.update_bearer_token(renewed_jwt)
    fn update_bearer_token(&self, token: &str) -> PyResult<()> {
        self.inner.update_bearer_token(token).map_err(to_py_err)
    }
}
