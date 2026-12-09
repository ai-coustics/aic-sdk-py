// NOTE: Doc comments on Python-facing items are Google-style Python docstrings.
// rustdoc reads the indented bodies of their sections as Rust code blocks,
// which do not parse.
#![allow(rustdoc::invalid_rust_codeblocks)]

use std::mem::ManuallyDrop;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::time::Duration;

use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use tokio::runtime::Runtime;

mod analyzer;
mod audio_config;
mod energy_vad;
mod enhancer;
mod error;
mod experimental;
mod file_analyzer;
mod model;
mod otel_config;
mod vad;

unsafe extern "C" {
    /// Identifies the caller to the SDK. Exported by libaic but not declared in its header.
    safe fn aic_set_sdk_wrapper_id(id: u32);
}

// Re-export the to_py_err function for use in other modules
pub(crate) use error::to_py_err;

/// Returns the version of the ai-coustics core SDK library used by this package.
///
/// Note:
///     This is not necessarily the same as this package's version.
///
/// Returns:
///     The library version as a string.
///
/// Example:
///     >>> version = aic.get_sdk_version()
///     >>> print(f"ai-coustics SDK version: {version}")
#[gen_stub_pyfunction(module = "aic_sdk")]
#[pyfunction]
fn get_sdk_version() -> &'static str {
    aic_sdk::get_sdk_version()
}

/// Returns the model version number compatible with this SDK build.
///
/// Returns:
///     The compatible model version number.
#[gen_stub_pyfunction(module = "aic_sdk")]
#[pyfunction]
fn get_compatible_model_version() -> u32 {
    aic_sdk::get_compatible_model_version()
}

// Internal integration hook: available at runtime but intentionally omitted from public stubs.
#[pyfunction]
fn set_sdk_id(id: u32) {
    aic_set_sdk_wrapper_id(id);
}

/// Owns the Tokio runtime so it can be shut down at interpreter exit.
///
/// pyo3-async-runtimes only accepts a `&'static Runtime`, so the runtime is
/// boxed and leaked into this pointer during module initialization. The pointer
/// is reclaimed exactly once by [`shutdown_runtime`].
static RUNTIME_PTR: AtomicPtr<Runtime> = AtomicPtr::new(std::ptr::null_mut());

/// Set when the interpreter starts shutting down, at the start of [`shutdown_runtime`].
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

/// Whether the interpreter is shutting down. From then on, objects must not
/// wake threads that wait in native code: a daemon
/// thread that resumes while the interpreter finalizes can crash it.
pub(crate) fn shutting_down() -> bool {
    SHUTTING_DOWN.load(Ordering::Acquire)
}

/// A value that is leaked instead of dropped while the interpreter shuts down,
/// for values whose drop wakes threads that wait in native code. The process
/// exits right after.
pub(crate) struct LeakOnShutdown<T>(ManuallyDrop<T>);

impl<T> LeakOnShutdown<T> {
    pub(crate) fn new(value: T) -> Self {
        Self(ManuallyDrop::new(value))
    }
}

impl<T> Deref for LeakOnShutdown<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> DerefMut for LeakOnShutdown<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T> Drop for LeakOnShutdown<T> {
    fn drop(&mut self) {
        if !shutting_down() {
            // SAFETY: Dropped once, here, and not used afterwards.
            unsafe { ManuallyDrop::drop(&mut self.0) };
        }
    }
}

/// Shuts down the Tokio runtime, joining all of its worker and blocking threads.
///
/// This is registered with `atexit` so it runs at the very start of interpreter
/// finalization, while the interpreter (and every thread state) is still fully
/// alive. pyo3-async-runtimes completes each async call by acquiring the GIL on
/// a Tokio thread to resolve the asyncio future, and then dropping the Python
/// handles it captured (the future and the task locals) on that same thread. If
/// the interpreter finalizes while such a completion is still in flight, the
/// Tokio thread touches torn-down interpreter state and the process crashes
/// (a SIGSEGV inside the garbage collector, or a fatal error raised by
/// `PyGILState_Release`).
///
/// Joining every Tokio thread here — with the GIL released, so any in-flight
/// completion can acquire it and run to completion — guarantees that no Tokio
/// thread touches Python after this function returns.
#[pyfunction]
fn shutdown_runtime(py: Python<'_>) {
    SHUTTING_DOWN.store(true, Ordering::Release);

    // The notifier thread touches Python too, so it must be joined before
    // finalization as well.
    experimental::stop_notifier(py);

    let ptr = RUNTIME_PTR.swap(std::ptr::null_mut(), Ordering::AcqRel);
    if ptr.is_null() {
        return;
    }

    // SAFETY: `ptr` was produced by `Box::into_raw` during module initialization
    // and is swapped out of `RUNTIME_PTR` exactly once (the atomic swap above),
    // giving us unique ownership. No async work is started after `atexit` runs,
    // so the `&'static` reference handed to pyo3-async-runtimes is no longer used.
    let runtime = unsafe { Box::from_raw(ptr) };

    // Release the GIL so a completion blocked on `PyGILState_Ensure` can acquire
    // it and finish while we wait for the runtime's threads to join.
    py.detach(move || {
        runtime.shutdown_timeout(Duration::from_secs(10));
    });
}

/// The native extension. The `aic_sdk` package re-exports its public API, and
/// the classes report `aic_sdk` as their module.
#[pymodule]
#[pyo3(name = "_core")]
fn aic_sdk_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let num_runtime_threads = std::env::var("AIC_NUM_RUNTIME_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1);

    // Build the Tokio runtime ourselves (rather than via `init`) so we retain
    // ownership and can join its threads at interpreter exit. See
    // `shutdown_runtime` for why this matters.
    if RUNTIME_PTR.load(Ordering::Acquire).is_null() {
        let mut builder = tokio::runtime::Builder::new_multi_thread();
        builder
            .thread_name("aic-sdk-async-runtime")
            .worker_threads(num_runtime_threads)
            .enable_all();
        let runtime = builder.build().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("failed to build Tokio runtime: {e}"))
        })?;

        let runtime_ptr = Box::into_raw(Box::new(runtime));
        RUNTIME_PTR.store(runtime_ptr, Ordering::Release);
        // SAFETY: `runtime_ptr` was just allocated and is only freed by
        // `shutdown_runtime` at interpreter exit, after which no async work runs.
        let runtime_ref: &'static Runtime = unsafe { &*runtime_ptr };
        let _ = pyo3_async_runtimes::tokio::init_with_runtime(runtime_ref);

        // Join the runtime's threads before the interpreter tears down thread
        // states, otherwise pyo3-async-runtimes completions racing finalization
        // crash the process.
        let atexit = m.py().import("atexit")?;
        atexit.call_method1("register", (wrap_pyfunction!(shutdown_runtime, m)?,))?;
    }

    // Ensure the Tokio runtime is initialized so that async functions
    // can be used immediately after importing the module.
    let _ = pyo3_async_runtimes::tokio::get_runtime();

    m.add_function(wrap_pyfunction!(get_sdk_version, m)?)?;
    m.add_function(wrap_pyfunction!(get_compatible_model_version, m)?)?;
    m.add_function(wrap_pyfunction!(set_sdk_id, m)?)?;
    m.add_function(wrap_pyfunction!(analyzer::analyzer_pair, m)?)?;
    m.add_class::<model::Model>()?;
    m.add_class::<otel_config::OtelConfig>()?;
    m.add_class::<enhancer::EnhancerContext>()?;
    m.add_class::<audio_config::AudioConfig>()?;
    m.add_class::<enhancer::EnhancerParameter>()?;
    m.add_class::<enhancer::Enhancer>()?;
    m.add_class::<energy_vad::EnergyVadContext>()?;
    m.add_class::<vad::VadParameter>()?;
    m.add_class::<vad::VadContext>()?;
    m.add_class::<vad::Vad>()?;
    m.add_class::<analyzer::AnalysisResult>()?;
    m.add_class::<analyzer::Collector>()?;
    m.add_class::<analyzer::Analyzer>()?;
    m.add_class::<file_analyzer::FileAnalyzer>()?;

    // Register custom exception classes
    m.add_class::<error::ParameterOutOfRangeError>()?;
    m.add_class::<error::NotInitializedError>()?;
    m.add_class::<error::AudioConfigUnsupportedError>()?;
    m.add_class::<error::AudioConfigMismatchError>()?;
    m.add_class::<error::ProcessingNotAllowedError>()?;
    m.add_class::<error::InternalError>()?;
    m.add_class::<error::ParameterFixedError>()?;
    m.add_class::<error::LicenseFormatInvalidError>()?;
    m.add_class::<error::LicenseVersionUnsupportedError>()?;
    m.add_class::<error::LicenseExpiredError>()?;
    m.add_class::<error::ModelInvalidError>()?;
    m.add_class::<error::ModelVersionUnsupportedError>()?;
    m.add_class::<error::ModelTypeUnsupportedError>()?;
    m.add_class::<error::FilePathInvalidError>()?;
    m.add_class::<error::FileSystemError>()?;
    m.add_class::<error::ModelDataUnalignedError>()?;
    m.add_class::<error::ModelDownloadError>()?;
    m.add_class::<error::TokenUnsupportedError>()?;
    m.add_class::<error::UnknownError>()?;

    experimental::register(m)?;

    Ok(())
}

/// Gathers the information to generate the stub files.
///
/// The classes are declared in the `aic_sdk` package and its subpackages, while
/// the native module is `aic_sdk._core`. pyo3-stub-gen would take the module name
/// from `module-name` in `pyproject.toml` and reject classes outside of it, so
/// it is given the package name instead. It writes the stubs next to the
/// package's `__init__.py` files in `python/`.
pub fn stub_info() -> pyo3_stub_gen::Result<pyo3_stub_gen::StubInfo> {
    let manifest_dir: &std::path::Path = env!("CARGO_MANIFEST_DIR").as_ref();
    pyo3_stub_gen::StubInfo::from_project_root(
        "aic_sdk".to_string(),
        manifest_dir.join("python"),
        true,
        pyo3_stub_gen::StubGenConfig::default(),
    )
}
