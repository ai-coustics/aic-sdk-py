use super::{
    batch_enhancer::BatchEnhancerState,
    lend_cell::{LendCell, Lent},
    task::{Task, TaskBorrowError},
};
use crate::{audio_config::AudioConfig, enhancer::EnhancerParameter, to_py_err};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::{Arc, Weak};

type Stream = aic_sdk::experimental::BatchEnhancerStream<'static>;

/// Enhances one audio stream of a `BatchEnhancer`.
///
/// It is created with `BatchEnhancer.create_stream()`. It works like an
/// `Enhancer` with its own audio configuration and parameters, except that
/// `process()` waits for the enhancer to run the model on the blocks that the
/// streams submitted to the batch. `process_async()` awaits it instead, so
/// one event loop can drive many streams.
///
/// A stream can move between threads, but calls to `initialize()`, `process()`
/// and `process_async()` must not overlap: calling one of them while another
/// one is running on the same stream, or while the future of a
/// `process_async()` call is not done yet, raises `RuntimeError`.
///
/// Change parameter values via the thread-safe `BatchEnhancerStreamContext`.
/// `get_context()` is also safe to call from any thread.
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk.experimental", frozen)]
pub struct BatchEnhancerStream {
    /// Lent to one process call at a time, and to the task of a process_async()
    /// call until its future is dropped.
    stream: Arc<LendCell<Stream, Weak<Task>>>,
    context: Arc<aic_sdk::experimental::BatchEnhancerStreamContext>,
    enhancer_state: Arc<BatchEnhancerState>,
}

impl BatchEnhancerStream {
    pub(super) fn new(stream: Stream, enhancer_state: Arc<BatchEnhancerState>) -> Self {
        Self {
            context: Arc::new(stream.context()),
            stream: Arc::new(LendCell::new(stream)),
            enhancer_state,
        }
    }

    /// Borrows the stream until the returned value is dropped.
    ///
    /// Fails if the stream is already borrowed, unless a cancelled process_async()
    /// future has it. Then that future is dropped first.
    fn borrow_stream(
        &self,
        py: Python<'_>,
        task: Option<&Arc<Task>>,
    ) -> PyResult<Lent<Stream, Weak<Task>>> {
        self.stream
            .borrow_for_task(py, task)
            .map_err(|error| match error {
                TaskBorrowError::Closed => stream_closed(),
                TaskBorrowError::SyncBusy => PyRuntimeError::new_err(
                    "An initialize() or process() call is running on this BatchEnhancerStream",
                ),
                TaskBorrowError::AsyncBusy => PyRuntimeError::new_err(
                    "The future of a process_async() call on this BatchEnhancerStream is not done yet",
                ),
                TaskBorrowError::Python(error) => error,
            })
    }

    /// Calls `f` on the stream with the GIL released.
    fn with<R: Send>(
        &self,
        py: Python<'_>,
        f: impl FnOnce(&mut Stream) -> Result<R, aic_sdk::Error> + Send,
    ) -> PyResult<R> {
        let mut stream = self.borrow_stream(py, None)?;
        py.detach(|| f(&mut stream))
            .map_err(|error| self.enhancer_state.py_err_for(error))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl BatchEnhancerStream {
    /// Configures the stream for a specific audio format.
    ///
    /// For the lowest delay use the sample rate and block size returned by
    /// `Model.get_optimal_sample_rate()` and `Model.get_optimal_block_size()`.
    ///
    /// Discards all processing state, including the block of a cancelled
    /// `process_async()` call. The configured stream parameters are retained.
    ///
    /// If initialization fails, the stream is left uninitialized.
    ///
    /// Args:
    ///     config: Audio configuration. Its blocks must not be longer than
    ///         `BatchEnhancer.max_block_duration`, which is rounded up to whole
    ///         model hops.
    ///
    /// Raises:
    ///     AudioConfigUnsupportedError: If the audio configuration is
    ///         unsupported.
    ///     RuntimeError: If an `initialize()` or `process()` call is running on
    ///         this stream, or the future of a `process_async()` call is not
    ///         done yet.
    ///     ValueError: If the stream is closed.
    fn initialize(&self, py: Python<'_>, config: &AudioConfig) -> PyResult<()> {
        let config: aic_sdk::AudioConfig = config.into();
        self.with(py, |stream| stream.initialize(&config))
    }

    /// Returns a control handle for this stream.
    ///
    /// It can be called at any time and from any thread. The handle
    /// remains valid after the stream is closed.
    fn get_context(&self) -> BatchEnhancerStreamContext {
        BatchEnhancerStreamContext {
            inner: Arc::clone(&self.context),
        }
    }

    /// Releases the stream, so the enhancer can create another one. Does
    /// nothing if it is already closed.
    ///
    /// Waits for a running `process()` call to return. If the future of a
    /// `process_async()` call is not done yet, that future raises
    /// `ValueError`.
    fn close(&self, py: Python<'_>) {
        if !self.stream.close() {
            return;
        }

        let task = self.stream.holder().and_then(|task| task.upgrade());
        if let Some(task) = &task {
            task.cancel_future();
        }

        // Destroying the stream discards a submitted block.
        py.detach(|| drop(self.stream.take_when_returned()));
        if let Some(task) = task {
            task.fail_soon(py, stream_closed());
        }
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    /// Closes the stream.
    #[pyo3(signature = (_exc_type, _exc_value, _traceback))]
    fn __exit__(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "type[builtins.BaseException] | None", imports = ("builtins")))]
        _exc_type: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "builtins.BaseException | None", imports = ("builtins")))]
        _exc_value: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "types.TracebackType | None", imports = ("types")))]
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        self.close(py);
        Ok(false)
    }
}

// Separate impl block for numpy methods: numpy types don't implement PyStubType,
// so this block is excluded from stub generation and its stub is added in
// stub-gen/src/main.rs.
#[pymethods]
impl BatchEnhancerStream {
    /// Enhances a mono float32 audio block and returns the enhanced block.
    ///
    /// The input must be a 1D NumPy array of mono float32 samples. Read-only and
    /// strided arrays are supported.
    ///
    /// The input is copied and left unchanged. On success, the method returns a new
    /// 1D float32 array with the same length. On failure, it raises an exception
    /// instead of returning an audio block.
    ///
    /// Do not modify the input array from another thread until this call returns.
    ///
    /// Blocks until the enhancer has run the model on it, together with the
    /// blocks that the other streams submitted to the batch. The GIL is
    /// released while waiting.
    ///
    /// Blocks that do not complete a model hop can be ready immediately.
    ///
    /// If a cancelled `process_async()` call left a block that the enhancer
    /// has not processed yet, waits for it first and discards its output.
    ///
    /// The block length must match `block_size` from initialization, or if
    /// `variable_block_size` was enabled, must be less than or equal to `block_size`.
    ///
    /// Raises:
    ///     NotInitializedError: If the stream has not been initialized.
    ///     AudioConfigMismatchError: If the block size does not match the
    ///         configuration.
    ///     ProcessingNotAllowedError: If authorization or usage reporting fails, or the
    ///         enhancer is closed.
    ///     InternalError: If the model failed. The enhancer cannot be used
    ///         anymore.
    ///     RuntimeError: If an `initialize()` or `process()` call is running
    ///         on this stream, or the future of a `process_async()` call is
    ///         not done yet.
    ///     ValueError: If the stream is closed.
    fn process<'py>(
        &self,
        audio: numpy::PyReadonlyArray1<'py, f32>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f32>>> {
        let mut array = audio.as_array().as_standard_layout().into_owned();
        let samples = array.as_slice_mut().expect("standard layout is contiguous");
        self.with(py, |stream| stream.process(samples))?;

        // Move the owned, already-processed array into a numpy array without copying.
        use numpy::IntoPyArray;
        Ok(array.into_pyarray(py))
    }

    /// Enhances a mono float32 audio block like `process()`, but returns an
    /// asyncio future of the enhanced block instead of blocking, so one
    /// event loop can drive many streams. It must be called from a coroutine
    /// running on that loop.
    ///
    /// The input must be a 1D NumPy array of mono float32 samples. Read-only and
    /// strided arrays are supported.
    ///
    /// The input is copied and left unchanged. The future resolves to a new 1D
    /// float32 array with the same length, or raises an exception without returning
    /// an audio block.
    ///
    /// Do not modify the input array from another thread while this method is
    /// copying it. Once process_async() returns, the input can be modified or reused
    /// without waiting for the future. Waiting for the result does not block the
    /// event loop; native processing runs with the GIL released.
    ///
    /// If an earlier call left a block pending, the new future waits for that
    /// block and discards its output before submitting its own. Otherwise,
    /// submission happens before `process_async()` returns.
    ///
    /// Cancelling the future before submission leaves no new block to process.
    /// After submission, cancelling the future does not cancel the block: processing
    /// continues, but its output is lost. The next process() or process_async() call
    /// waits for that result and discards it before submitting its own block,
    /// preserving the stream's processing history.
    ///
    /// Closing or reinitializing the stream after cancellation discards an outstanding
    /// block instead of waiting for its result.
    ///
    /// The block length must match `block_size` from initialization, or if
    /// `variable_block_size` was enabled, must be less than or equal to `block_size`.
    ///
    /// Raises:
    ///     NotInitializedError: If the stream has not been initialized.
    ///     AudioConfigMismatchError: If the block size does not match the
    ///         configuration.
    ///     ProcessingNotAllowedError: If authorization or usage reporting fails, or the
    ///         enhancer is closed.
    ///     InternalError: If the model failed. The enhancer cannot be used
    ///         anymore.
    ///     RuntimeError: If no event loop is running, an `initialize()` or
    ///         `process()` call is running on this stream, or the future of a
    ///         `process_async()` call is not done yet.
    ///     ValueError: If the stream is closed, also if that happens before
    ///         the future is done.
    fn process_async<'py>(
        &self,
        audio: numpy::PyReadonlyArray1<'py, f32>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut samples = audio.as_array().to_vec();

        // Check for a running event loop before borrowing the stream.
        Task::spawn(py, |task| {
            let mut stream = self.borrow_stream(py, Some(task))?;
            let enhancer_state = Arc::clone(&self.enhancer_state);
            Ok(async move {
                let result = stream.process_async(&mut samples).await;

                // Return the stream before attaching to Python, which may run
                // finalizers that call stream.close().
                drop(stream);

                result.map_err(|error| enhancer_state.py_err_for(error))?;
                Python::attach(|py| {
                    use numpy::IntoPyArray;
                    Ok(samples.into_pyarray(py).into_any().unbind())
                })
            })
        })
    }
}

/// Thread-safe control handle for a `BatchEnhancerStream`.
///
/// Create one with `BatchEnhancerStream.get_context()`. All contexts created
/// from a stream share its state, and remain valid after the stream is closed.
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk.experimental", frozen)]
pub struct BatchEnhancerStreamContext {
    inner: Arc<aic_sdk::experimental::BatchEnhancerStreamContext>,
}

#[gen_stub_pymethods]
#[pymethods]
impl BatchEnhancerStreamContext {
    /// Modifies an enhancement parameter.
    ///
    /// All parameters can be changed during audio processing. This function
    /// can be called from any thread.
    ///
    /// The parameter change applies from the next submission on. For already
    /// submitted blocks, the previous parameter value is used.
    ///
    /// Args:
    ///     parameter: Parameter to modify.
    ///     value: New parameter value. See parameter documentation for ranges.
    ///
    /// Raises:
    ///     ParameterOutOfRangeError: If the parameter value is out of range.
    ///
    /// Example:
    ///     >>> stream_context.set_parameter(
    ///     ...     EnhancerParameter.EnhancementLevel, 0.8
    ///     ... )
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
    ///     parameter: Parameter to query.
    ///
    /// Returns:
    ///     The current parameter value.
    ///
    /// Example:
    ///     >>> level = stream_context.get_parameter(
    ///     ...     EnhancerParameter.EnhancementLevel
    ///     ... )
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

    /// Requests a reset of internal processing state and buffers before the next processing call.
    ///
    /// The reset applies at the next submission, after any in-flight processing call
    /// has completed.
    ///
    /// Reset does not cancel a submitted block. Await its result and discard
    /// it when interrupting or seeking the stream. Discard queued output before resuming.
    ///
    /// If a process_async() call was cancelled after submission, the next process()
    /// or process_async() call waits for and discards its result before applying the reset.
    ///
    /// For a clean stream boundary, stop submitting audio, wait for in-flight processing
    /// to finish, reset, discard any queued output, and then resume processing.
    /// The stream stays initialized and retains its configured settings.
    fn reset(&self) {
        self.inner.reset();
    }

    /// Returns the delay applied to the audio, in samples, for the current
    /// audio configuration.
    ///
    /// This value includes algorithmic processing delay and internal audio
    /// buffering. The audio enhanced by `process()` or `process_async()` is
    /// this many samples behind its input. It does not include execution time
    /// or time spent waiting for the batch to run. Use this value to
    /// synchronize enhanced audio with other streams or to implement delay
    /// compensation in the application.
    ///
    /// Delay behavior:
    ///     - Before initialization: Returns the base processing delay using
    ///       the stream's optimal block size at its native sample rate
    ///     - After initialization: Returns the actual delay for the configured
    ///       audio format, including any additional buffering introduced by a
    ///       non-optimal block size
    ///
    /// Important:
    ///     After initialization, the delay value is expressed in samples at the
    ///     sample rate configured during `initialize()`. To convert to time
    ///     units: `delay_ms = (delay_samples * 1000) / sample_rate`
    ///
    /// Note:
    ///     Using a block size different from the optimal value returned by
    ///     `Model.get_optimal_block_size()` will increase the delay beyond the
    ///     stream's base latency.
    ///
    /// Returns:
    ///     The delay in samples.
    fn get_audio_delay(&self) -> usize {
        self.inner.audio_delay()
    }
}

fn stream_closed() -> PyErr {
    PyValueError::new_err("The BatchEnhancerStream is closed")
}
