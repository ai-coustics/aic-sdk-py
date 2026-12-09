use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::analyzer::AnalysisResult;
use crate::model::Model;
use crate::to_py_err;

/// Analyzes complete mono audio buffers.
///
/// FileAnalyzer is a convenience wrapper around a Collector and Analyzer pair for non-real-time
/// analysis of audio that is already loaded in memory.
///
/// Each call to analyze() configures the collector for mono input with the model's optimal block
/// size. It analyzes independent five-second windows, advancing the start of each window by
/// step_samples.
///
/// For streaming analysis, use analyzer_pair() directly.
///
/// Example:
///
///     >>> analyzer = aic.FileAnalyzer(model, license_key)
///     >>> results = analyzer.analyze(audio, 16000)
///     >>> print(results[0].risk_score)
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk")]
pub struct FileAnalyzer {
    // `inner` is declared before `model` so it is dropped first: the collector/analyzer are torn
    // down while the borrowed model is still alive.
    //
    // `inner` borrows the model with a `'static` lifetime that we manufacture in `new`. The borrow
    // is kept valid by the `model` handle below; see the SAFETY note there.
    inner: aic_sdk::FileAnalyzer<'static, 'static>,
    // Strong reference to the Python Model. It keeps the underlying `aic_sdk::Model` (and its C
    // weights) alive and pinned for as long as this FileAnalyzer, which is what makes the `'static`
    // borrow stored in `inner` sound. Never read directly, only held for keep-alive + drop order.
    #[allow(dead_code)]
    model: Py<Model>,
}

#[gen_stub_pymethods]
#[pymethods]
impl FileAnalyzer {
    /// Creates a new file analyzer.
    ///
    /// The collector is not initialized until analyze() is called. This lets the same FileAnalyzer
    /// instance analyze mono buffers with different sample rates or step sizes.
    ///
    /// Args:
    ///     model: The loaded analysis model.
    ///     license_key: License key for the ai-coustics SDK
    ///         (generate your key at <https://developers.ai-coustics.com/>)
    ///
    /// Raises:
    ///     LicenseFormatInvalidError: If the license key format is incorrect.
    ///     LicenseVersionUnsupportedError: If the license version is not compatible with the SDK version.
    ///     LicenseExpiredError: If the license key has expired.
    ///     ModelTypeUnsupportedError: If the model is not an analysis model.
    ///
    /// Example:
    ///     >>> analyzer = aic.FileAnalyzer(model, license_key)
    #[new]
    fn new(model: &Bound<'_, Model>, license_key: &str) -> PyResult<Self> {
        // Identify as the Python wrapper before any SDK object is created. Must stay first: the
        // `aic_sdk::FileAnalyzer::new` call below creates an analyzer pair, which sets the Rust
        // wrapper id; the SDK keeps the first id it is given, so this one wins.
        crate::aic_set_sdk_wrapper_id(3);

        let model_ref = model.borrow();

        // SAFETY: We extend the borrow of the model to `'static`. This is sound because:
        // - `self.model` below holds a strong `Py<Model>` reference, keeping the Python Model
        //   object (and therefore the `aic_sdk::Model` it owns) alive for at least as long as
        //   this FileAnalyzer (and `inner`, which holds the borrow).
        // - pyo3 stores a pyclass's contents at a stable heap address and never relocates them
        //   while a reference is held, so the pointer stays valid for the object's lifetime.
        // - `Model` exposes no `&mut self` methods to Python, so pyo3 never hands out a
        //   `&mut aic_sdk::Model` that could alias this shared reference.
        let model_static: &'static aic_sdk::Model<'static> =
            unsafe { std::mem::transmute(&model_ref.inner) };

        let inner = aic_sdk::FileAnalyzer::new(model_static, license_key).map_err(to_py_err)?;

        // Drop the borrow guard before storing the owned handle; `model_static` keeps pointing at
        // the same stable storage that `self.model` now keeps alive.
        drop(model_ref);

        Ok(Self {
            inner,
            model: model.clone().unbind(),
        })
    }
}

// Separate impl block for numpy methods — numpy types don't implement PyStubType,
// so its method stubs and matching docstrings are supplied by stub-gen/src/main.rs.
#[pymethods]
impl FileAnalyzer {
    /// Analyzes a complete mono audio buffer.
    ///
    /// The input must contain mono float32 samples at sample_rate. No channel mixing
    /// is performed. The collector handles resampling to the model's native sample rate.
    ///
    /// The analyzer evaluates five-second windows. FileAnalyzer buffers a window starting
    /// at sample 0, runs the analyzer once, resets, then repeats with a window starting
    /// step_samples later. If audio is shorter than or equal to five seconds, it is padded
    /// with silence and a single result is returned. For longer signals, only complete
    /// five-second windows are analyzed after the first window.
    ///
    /// Args:
    ///     audio: 1D NumPy array of mono float32 samples to analyze.
    ///     sample_rate: Sample rate of audio in Hz.
    ///     step_samples: Number of samples to advance between analysis results. Defaults
    ///            to the model's window size (no overlap) if None.
    ///
    /// Returns:
    ///     A list of AnalysisResult values, one per analysis window.
    ///
    /// Raises:
    ///     AudioConfigUnsupportedError: If the sample rate or step size is unsupported.
    ///
    /// Example:
    ///
    ///     >>> results = analyzer.analyze(audio, 16000)
    ///     >>> print(results[0].risk_score)
    #[pyo3(signature = (audio, sample_rate, step_samples=None))]
    pub fn analyze<'py>(
        &mut self,
        audio: numpy::PyReadonlyArray1<'py, f32>,
        sample_rate: u32,
        step_samples: Option<usize>,
        py: Python<'py>,
    ) -> PyResult<Vec<AnalysisResult>> {
        let view = audio.as_array();

        let inner = &mut self.inner;

        // The heavy native work (initialize + buffer + analyze) runs without the GIL so other
        // Python threads can make progress.
        let results = py
            .detach(move || {
                // Pass the samples through directly when already contiguous (the common case);
                // only a strided view needs a normalizing copy.
                match view.as_slice() {
                    Some(slice) => inner.analyze(slice, sample_rate, step_samples),
                    None => {
                        let owned = view.as_standard_layout();
                        inner.analyze(
                            owned.as_slice().expect("standard layout is contiguous"),
                            sample_rate,
                            step_samples,
                        )
                    }
                }
            })
            .map_err(to_py_err)?;

        Ok(results.into_iter().map(AnalysisResult::from).collect())
    }
}
