//! The experimental API, exposed as `aic_sdk.experimental`. It may change or be
//! removed in any release, without a deprecation period.

mod batch_enhancer;
mod batch_enhancer_stream;
mod handover_detector;
mod lend_cell;
mod py_future;
mod task;

pub(crate) use batch_enhancer::{Backend, BatchEnhancer};
pub(crate) use batch_enhancer_stream::{BatchEnhancerStream, BatchEnhancerStreamContext};
pub(crate) use task::stop_notifier;

use handover_detector::{HandoverDetector, HandoverDetectorContext, HandoverDetectorParameter};

use crate::error::{
    BackendUnsupportedError, DeviceOutOfMemoryError, DeviceUnavailableError, TooManyStreamsError,
};
use pyo3::prelude::*;
use std::sync::{Mutex, MutexGuard};

/// Attaches the experimental API to the native module as `_experimental`, which
/// the `aic_sdk.experimental` package re-exports.
///
/// It is set as an attribute rather than added as a submodule, so it stays out
/// of the native module's `__all__`, and `import aic_sdk` does not include it.
pub(crate) fn register(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = PyModule::new(parent.py(), "experimental")?;
    module.add_class::<HandoverDetector>()?;
    module.add_class::<HandoverDetectorContext>()?;
    module.add_class::<HandoverDetectorParameter>()?;
    module.add_class::<Backend>()?;
    module.add_class::<BatchEnhancer>()?;
    module.add_class::<BatchEnhancerStream>()?;
    module.add_class::<BatchEnhancerStreamContext>()?;
    module.add_class::<TooManyStreamsError>()?;
    module.add_class::<BackendUnsupportedError>()?;
    module.add_class::<DeviceUnavailableError>()?;
    module.add_class::<DeviceOutOfMemoryError>()?;
    parent.setattr("_experimental", module)
}

/// Locks a mutex, ignoring poisoning: a panic does not leave the data inconsistent.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
