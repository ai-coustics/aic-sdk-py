use super::{BatchEnhancerStream, lock};
use crate::{
    LeakOnShutdown, audio_config::AudioConfig, error::ProcessingNotAllowedError, model::Model,
    otel_config::OtelConfig, to_py_err,
};
use pyo3::{exceptions::PyValueError, prelude::*};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};
use std::{
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};
use tokio::time::Instant;

/// Where a `BatchEnhancer` runs its model.
#[gen_stub_pyclass_enum]
#[pyclass(module = "aic_sdk.experimental", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub enum Backend {
    /// On the CPU, single-threaded.
    ///
    /// Multiple batch enhancers can be created to batch process audio in
    /// different threads/cores, or to switch between different enhancement
    /// models at runtime.
    Cpu,
    /// On an NVIDIA GPU.
    ///
    /// Requires CUDA 13.0 or newer (driver R580+).
    ///
    /// The enhancer uses the GPU device associated with CUDA ordinal 0. Device
    /// selection can be controlled by setting the `CUDA_VISIBLE_DEVICES` and
    /// `CUDA_DEVICE_ORDER` environment variables before the process is
    /// launched. Refer to the
    /// [CUDA documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)
    /// for further details.
    ///
    /// cuBLAS and cuDNN are loaded when the enhancer is created. They are
    /// installed with the `cuda` extra (`pip install aic-sdk[cuda]`), which
    /// allows them to be shared with other CUDA accelerated packages, such as
    /// PyTorch.
    Cuda,
}

impl From<Backend> for aic_sdk::experimental::Backend {
    fn from(backend: Backend) -> Self {
        match backend {
            Backend::Cpu => aic_sdk::experimental::Backend::Cpu,
            Backend::Cuda => aic_sdk::experimental::Backend::Cuda,
        }
    }
}

/// The enhancer while it runs.
struct Running {
    handle: aic_sdk::experimental::BatchEnhancerHandle<'static>,
    /// Disconnects once the enhancer task has ended and dropped the enhancer.
    done: mpsc::Receiver<()>,
}

/// Enhances many streams of audio at once.
///
/// The enhancer aggregates the audio submitted by its associated streams, constructs a batch with them,
/// and runs it through the model. This is more efficient than running an `Enhancer` for each stream separately.
///
/// The compute scales with the size of the batch. With an empty batch, the enhancer does not run the model at all.
/// Processing larger batches is generally more efficient than processing several smaller ones.
///
/// Audio configuration can be set separately for each stream.
/// Each stream submits one audio block at a time. The maximum length of that audio block is
/// determined by `max_block_duration`.
///
/// The enhancer pre-allocates enough memory for `max_streams` streams to run blocks of
/// `max_block_duration` each.
///
/// The requested maximum duration is rounded up to whole model hops.
/// Use `max_block_duration` to query the effective limit,
/// which may be greater than the value supplied at creation.
///
/// The same `Model` instance may be passed to the constructor more than once:
/// each call creates an independent enhancer that shares the underlying model
/// data internally.
///
/// Streams are created with `create_stream()`, up to `max_streams` at a time,
/// each with its own audio configuration. Each block of audio is submitted to
/// its stream with `BatchEnhancerStream.process()` or
/// `BatchEnhancerStream.process_async()`, which returns the enhanced block.
///
/// On construction, the enhancer spawns a task which runs the batch
/// periodically in the background. The enhanced output of each stream is
/// only ready once the batch it was submitted to has finished running. Tuning
/// the configuration is important to optimise the throughput and compute time
/// of each use case. More details are given below.
///
/// CPU backend:
///     Inference runs single-threaded on the CPU. Multiple batch enhancers can be created to batch process
///     audio in different threads/cores, or to switch between different enhancement models at runtime.
///
///     It is best to keep the block size similar across streams,
///     as the enhancer breaks the batch into smaller batches sharing the same block size, which is less efficient
///     than processing a single batch with uniform block size.
///
/// CUDA backend:
///     Inference runs using CUDA kernels on an NVIDIA GPU.
///     Multiple batch enhancers can be created to switch between different enhancement models at runtime.
///
///     It is best to keep the block size similar across streams,
///     as the enhancer builds a single batch by padding shorter blocks with silence to match the longest block, which
///     wastes compute and memory bandwidth.
///
///     Device memory is allocated and initialized in the constructor.
///     See `Backend.Cuda` for runtime requirements and device selection.
///
/// Choosing the batch timeout:
///     `batch_timeout` trades latency against throughput. The optimal value depends on the
///     synchronization of the audio streams.
///
///     In an application where streams are synchronized, ideally, all streams would submit their
///     audio blocks exactly at the same cadence. That would allow the enhancer to batch process all
///     audio blocks without waiting for any single stream. In reality, streams tend to submit their
///     audio blocks at different times. By default, the enhancer waits for all streams to submit
///     their audio in order to run efficiently, and often it will be held back by late streams. The
///     timeout limits how long the enhancer waits for those streams. It then runs a partial batch
///     with the audio blocks that have been submitted. It is best to set the timeout a little above
///     the spread between the streams. For a sufficiently large timeout, batches will tend to be full.
///
///     In an application where streams are not synchronized, a timeout becomes necessary to prevent
///     the enhancer waiting too long for a full batch. A shorter timeout reduces latency, but the batches are less full.
///     A longer timeout adds time between the runs, but gives fewer, fuller batches, which increases throughput.
///
///     An initialized stream that stops submitting, such as a paused one, prevents batches from
///     being scheduled early because that stream will never submit. Paused streams should either be
///     closed or submit silence to unblock the batch.
///
/// Example:
///     >>> from aic_sdk.experimental import BatchEnhancer
///     >>> with BatchEnhancer(
///     ...     model,
///     ...     license_key,
///     ...     max_streams=8,
///     ...     max_block_duration=0.032,
///     ...     batch_timeout=0.005,
///     ... ) as enhancer:
///     ...     config = AudioConfig.optimal(model, block_size=512)
///     ...     with enhancer.create_stream(config) as stream:
///     ...         enhanced = stream.process(audio)
#[gen_stub_pyclass]
#[pyclass(module = "aic_sdk.experimental", frozen)]
pub struct BatchEnhancer {
    /// `None` once closed.
    running: Mutex<Option<LeakOnShutdown<Running>>>,
    state: Arc<BatchEnhancerState>,
    max_block_duration: f64,
    batch_timeout: f64,
}

#[gen_stub_pymethods]
#[pymethods]
impl BatchEnhancer {
    /// Creates an enhancer and starts running batches in the background.
    ///
    /// Args:
    ///     model: Model instance to process. Must be an enhancement or bypass model.
    ///     license_key: License key for the ai-coustics SDK.
    ///     max_streams: Maximum number of streams that can be batched with this enhancer. Must be positive.
    ///     max_block_duration: Maximum length of a stream's audio block in seconds. Must be positive and finite.
    ///         It is rounded up to whole model hops.
    ///     batch_timeout: Batching timeout in seconds, measured from when the previous
    ///         batch was scheduled. Must be positive and finite. Running batches and
    ///         worker scheduling can delay the next batch beyond this interval.
    ///         See "Choosing the batch timeout".
    ///     backend: Where to run the model. Defaults to `Backend.Cpu`.
    ///     otel_config: Currently ignored.
    ///
    /// Raises:
    ///     ValueError: If a duration is not positive and finite.
    ///     ParameterOutOfRangeError: If `max_streams` is zero.
    ///     LicenseFormatInvalidError: If the license key format is incorrect.
    ///     LicenseVersionUnsupportedError: If the license version is not
    ///         compatible with the SDK version.
    ///     LicenseExpiredError: If the license key has expired.
    ///     ModelTypeUnsupportedError: If the model is not an enhancement or
    ///         bypass model.
    ///     BackendUnsupportedError: If the native library has no support for
    ///         `backend`.
    ///     DeviceUnavailableError: If `backend` is `Backend.Cuda` and no GPU, CUDA
    ///         driver, cuBLAS or cuDNN is available. `CUDA_VISIBLE_DEVICES`
    ///         must not be empty.
    ///     DeviceOutOfMemoryError: If the enhancer does not fit into GPU memory.
    ///         Reducing `max_streams` or `max_block_duration` reduces the
    ///         memory it needs.
    ///     InternalError: If an internal SDK error occurred.
    #[new]
    #[pyo3(signature = (
        model,
        license_key,
        max_streams,
        max_block_duration,
        batch_timeout,
        backend = Backend::Cpu,
        otel_config = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        model: &Bound<'_, Model>,
        license_key: &str,
        max_streams: usize,
        max_block_duration: f64,
        batch_timeout: f64,
        backend: Backend,
        otel_config: Option<&OtelConfig>,
    ) -> PyResult<Self> {
        // Identify as the Python wrapper before any SDK object is created, as
        // `Enhancer.__new__` does: the SDK keeps the first id it is given.
        crate::aic_set_sdk_wrapper_id(3);

        let max_block_duration = duration(max_block_duration, "max_block_duration")?;
        let batch_timeout = duration(batch_timeout, "batch_timeout")?;
        let otel_config: Option<aic_sdk::OtelConfig> = otel_config.map(Into::into);
        let model = model.borrow();
        let model = &model.inner;

        if backend == Backend::Cuda {
            py.import("aic_sdk.experimental._cuda")?
                .call_method0("preload_libraries")?;
        }

        // Creating the enhancer prepares the model, and on a GPU uploads it.
        let enhancer = py
            .detach(|| match &otel_config {
                Some(otel_config) => aic_sdk::experimental::BatchEnhancer::with_otel_config(
                    model,
                    backend.into(),
                    max_streams,
                    max_block_duration,
                    license_key,
                    otel_config,
                ),
                None => aic_sdk::experimental::BatchEnhancer::new(
                    model,
                    backend.into(),
                    max_streams,
                    max_block_duration,
                    license_key,
                ),
            })
            .map_err(to_py_err)?;

        let handle = enhancer.handle().clone();
        let max_block_duration = handle.max_block_duration();
        // Dropping the enhancer terminates its session, which returns streams
        // waiting for a batch.
        let enhancer = LeakOnShutdown::new(enhancer);
        let state = Arc::<BatchEnhancerState>::default();
        let (done_sender, done) = mpsc::channel();
        let run_state = Arc::clone(&state);
        pyo3_async_runtimes::tokio::get_runtime().spawn(async move {
            // Dropped after the enhancer, also when the runtime shuts down.
            let _done = done_sender;
            run(enhancer, &run_state, batch_timeout).await;
        });

        Ok(Self {
            running: Mutex::new(Some(LeakOnShutdown::new(Running { handle, done }))),
            state,
            max_block_duration: max_block_duration.as_secs_f64(),
            batch_timeout: batch_timeout.as_secs_f64(),
        })
    }

    /// The longest block a stream can submit, in seconds, after rounding up
    /// to whole model hops.
    #[getter]
    fn max_block_duration(&self) -> f64 {
        self.max_block_duration
    }

    /// Batching timeout in seconds, measured from when the previous batch was scheduled.
    ///
    /// Running batches and worker scheduling can delay the next batch beyond this interval.
    /// See "Choosing the batch timeout".
    #[getter]
    fn batch_timeout(&self) -> f64 {
        self.batch_timeout
    }

    /// Creates a stream, which can be used to process blocks of audio. It
    /// counts toward the enhancer's `max_streams` until it is closed.
    ///
    /// If `config` is provided, the stream is initialized with it. Otherwise,
    /// `BatchEnhancerStream.initialize()` must be called before audio is
    /// processed.
    ///
    /// Args:
    ///     config: Optional audio configuration. Its blocks must not be longer
    ///         than `max_block_duration`, which is rounded up to whole model
    ///         hops.
    ///
    /// Raises:
    ///     TooManyStreamsError: If the enhancer already has `max_streams`
    ///         streams.
    ///     AudioConfigUnsupportedError: If the audio configuration is
    ///         unsupported.
    ///     ProcessingNotAllowedError: If the enhancer is closed.
    #[pyo3(signature = (config = None))]
    fn create_stream(
        &self,
        py: Python<'_>,
        config: Option<&AudioConfig>,
    ) -> PyResult<BatchEnhancerStream> {
        let config: Option<aic_sdk::AudioConfig> = config.map(Into::into);
        let stream = py
            .detach(|| {
                let running = lock(&self.running);
                let Some(running) = running.as_ref() else {
                    return Ok(None);
                };
                let mut stream = running.handle.create_stream()?;
                if let Some(config) = &config {
                    stream.initialize(config)?;
                }
                Ok(Some(stream))
            })
            .map_err(to_py_err)?
            .ok_or_else(closed)?;
        Ok(BatchEnhancerStream::new(stream, Arc::clone(&self.state)))
    }

    /// Replaces the bearer token on a running enhancer.
    ///
    /// Use this when your license key is a JWT and needs to be refreshed
    /// before it expires. Calling this with a renewed token lets you stay authenticated
    /// without tearing down and recreating the enhancer: audio processing continues
    /// uninterrupted, the enhancer stays valid, and the new token is used for all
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
    /// Args:
    ///     token: The new JWT to install.
    ///
    /// Raises:
    ///     TokenUnsupportedError: If either the original or new token is not a JWT.
    ///     LicenseFormatInvalidError: If the token could not be parsed, or contains null bytes.
    ///     ProcessingNotAllowedError: If the enhancer is closed.
    ///
    /// Warning:
    ///     This method is not real-time safe. It locks a mutex and allocates memory.
    ///     Avoid calling it from audio threads.
    fn update_bearer_token(&self, py: Python<'_>, token: &str) -> PyResult<()> {
        py.detach(|| {
            lock(&self.running)
                .as_ref()
                .map(|running| running.handle.update_bearer_token(token))
        })
        .ok_or_else(closed)?
        .map_err(to_py_err)
    }

    /// Stops the enhancer and releases its memory, including GPU memory.
    ///
    /// Further audio submissions by associated streams are rejected with
    /// ProcessingNotAllowedError.
    ///
    /// Queued blocks are completed with ProcessingNotAllowedError. The corresponding
    /// process() call or process_async() future raises the error without returning audio.
    ///
    /// An in-flight model run discards its results if it observes termination before
    /// making them available. In that case, the corresponding processing calls or futures
    /// raise ProcessingNotAllowedError when the run finishes. Otherwise, enhanced output
    /// can still become available. Results already available before termination remain
    /// available to pending processing calls or futures.
    ///
    /// This method waits for the background batch task to finish, including any in-flight
    /// model run. Does nothing if the enhancer is already closed.
    ///
    /// The enhancer should be closed before the program exits.
    fn close(&self, py: Python<'_>) {
        // NOTE: Waking streams that wait in process() while the interpreter
        // finalizes can resume a daemon thread and crash the interpreter, so
        // the enhancer is left as it is. The process exits right after.
        if crate::shutting_down() {
            return;
        }
        py.detach(|| {
            let Some(running) = lock(&self.running).take() else {
                return;
            };
            self.state.mark_closed();
            running.handle.terminate_session();
            // Disconnects once the enhancer task has dropped the enhancer.
            let _ = running.done.recv();
            // The last owner of the native enhancer, which frees it.
            drop(running);
        });
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    /// Closes the enhancer.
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
    ) -> bool {
        self.close(py);
        false
    }
}

impl Drop for BatchEnhancer {
    fn drop(&mut self) {
        if crate::shutting_down() {
            // Left running, see `close`.
            return;
        }
        let running = self
            .running
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        let Some(running) = running else {
            return;
        };
        // Ends the enhancer task, without waiting for it.
        self.state.mark_closed();
        running.handle.terminate_session();
    }
}

/// Runs batches until the enhancer is terminated or fails. After each batch
/// finishes, waits for all active streams to have work queued or for the
/// remaining timeout, measured from when the previous batch was scheduled.
async fn run(
    mut enhancer: LeakOnShutdown<aic_sdk::experimental::BatchEnhancer<'static>>,
    state: &BatchEnhancerState,
    timeout: Duration,
) {
    let mut started = Instant::now();
    while !state.is_closed() {
        // `timeout` waits without a limit if the deadline overflows `Instant`.
        let remaining = timeout.saturating_sub(started.elapsed());
        let _ = tokio::time::timeout(remaining, enhancer.all_submitted()).await;
        started = Instant::now();
        let batch = tokio::task::spawn_blocking(move || {
            let result = enhancer.run();
            (enhancer, result)
        })
        .await;
        // Fails if the runtime shuts down, which drops the enhancer afterwards.
        let Ok((returned, result)) = batch else {
            return;
        };
        enhancer = returned;
        if result.is_err() {
            // The model failed. The streams receive the error.
            return;
        }
    }
}

/// Converts a duration in seconds, which must be positive and finite.
fn duration(seconds: f64, name: &str) -> PyResult<Duration> {
    Duration::try_from_secs_f64(seconds)
        .ok()
        .filter(|duration| !duration.is_zero())
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "{name} must be a positive, finite number of seconds, not {seconds}"
            ))
        })
}

/// Lifecycle information shared by an enhancer, its task and its streams.
#[derive(Default)]
pub(super) struct BatchEnhancerState {
    closed: AtomicBool,
}

impl BatchEnhancerState {
    /// Called before terminating: afterwards, waiting for submissions completes
    /// immediately, so the enhancer task would run without waiting until it stops.
    fn mark_closed(&self) {
        self.closed.store(true, Ordering::Release);
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Maps an SDK error, naming a closed enhancer as the reason when it is one.
    pub(super) fn py_err_for(&self, error: aic_sdk::Error) -> PyErr {
        match error {
            // The SDK's message names other reasons.
            aic_sdk::Error::ProcessingNotAllowed if self.is_closed() => closed(),
            error => to_py_err(error),
        }
    }
}

/// The error for using a closed enhancer.
fn closed() -> PyErr {
    PyErr::new::<ProcessingNotAllowedError, _>("The BatchEnhancer is closed")
}
