//! Bound and weak handles to an asyncio future.

use super::lock;
use pyo3::{intern, prelude::*, types::PyWeakrefReference};
use std::sync::Mutex;

/// An asyncio future kept alive while attached to Python.
pub(super) struct PyFuture<'py> {
    inner: Bound<'py, PyAny>,
}

impl<'py> PyFuture<'py> {
    /// Creates a future on the running event loop.
    pub(super) fn new(py: Python<'py>) -> PyResult<Self> {
        let event_loop = py
            .import(intern!(py, "asyncio"))?
            .call_method0(intern!(py, "get_running_loop"))?;

        let future = event_loop.call_method0(intern!(py, "create_future"))?;
        Ok(Self::from_bound(future))
    }

    pub(super) fn from_bound(future: Bound<'py, PyAny>) -> Self {
        Self { inner: future }
    }

    pub(super) fn into_bound(self) -> Bound<'py, PyAny> {
        self.inner
    }

    pub(super) fn downgrade(&self) -> PyResult<WeakPyFuture> {
        Ok(WeakPyFuture {
            inner: PyWeakrefReference::new(&self.inner)?.unbind(),
        })
    }

    pub(super) fn add_done_callback(&self, callback: impl IntoPyObject<'py>) -> PyResult<()> {
        self.inner
            .call_method1(intern!(self.inner.py(), "add_done_callback"), (callback,))?;
        Ok(())
    }

    pub(super) fn event_loop(&self) -> PyResult<Bound<'py, PyAny>> {
        self.inner
            .call_method0(intern!(self.inner.py(), "get_loop"))
    }

    pub(super) fn is_done(&self) -> PyResult<bool> {
        self.inner
            .call_method0(intern!(self.inner.py(), "done"))?
            .is_truthy()
    }

    /// Sets the result on the future's event loop, unless it is done already.
    pub(super) fn resolve(&self, result: PyResult<Py<PyAny>>) {
        let py = self.inner.py();
        let resolved = (|| {
            if self.is_done()? {
                return Ok(());
            }

            match result {
                Ok(output) => {
                    self.inner
                        .call_method1(intern!(py, "set_result"), (output,))?;
                }
                Err(error) => {
                    self.inner
                        .call_method1(intern!(py, "set_exception"), (error.into_value(py),))?;
                }
            }
            Ok::<_, PyErr>(())
        })();

        if let Err(error) = resolved {
            error.write_unraisable(py, None);
        }
    }
}

/// Does not keep the Python future or its callbacks alive.
pub(super) struct WeakPyFuture {
    inner: Py<PyWeakrefReference>,
}

impl WeakPyFuture {
    pub(super) fn upgrade<'py>(&self, py: Python<'py>) -> Option<PyFuture<'py>> {
        self.inner.bind(py).upgrade().map(PyFuture::from_bound)
    }

    pub(super) fn event_loop<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.upgrade(py)
            .map(|future| future.event_loop())
            .transpose()
    }

    /// Whether the future finished or was abandoned.
    pub(super) fn is_done(&self, py: Python<'_>) -> PyResult<bool> {
        match self.upgrade(py) {
            Some(future) => future.is_done(),
            None => Ok(true),
        }
    }

    /// Resolves the future on its event loop if it still exists.
    pub(super) fn resolve(&self, py: Python<'_>, result: PyResult<Py<PyAny>>) {
        if let Some(future) = self.upgrade(py) {
            future.resolve(result);
        }
    }

    /// Schedules failure on the future's event loop, from any attached thread.
    pub(super) fn fail_soon(&self, py: Python<'_>, error: PyErr) {
        let Ok(Some(event_loop)) = self.event_loop(py) else {
            return;
        };

        let callback = FailFuture {
            future: Self {
                inner: self.inner.clone_ref(py),
            },
            error: Mutex::new(Some(error)),
        };

        // A closed loop can reject scheduling; nobody awaits its futures.
        let _ = event_loop.call_method1(intern!(py, "call_soon_threadsafe"), (callback,));
    }
}

#[pyclass(frozen)]
struct FailFuture {
    future: WeakPyFuture,
    error: Mutex<Option<PyErr>>,
}

#[pymethods]
impl FailFuture {
    fn __call__(&self, py: Python<'_>) {
        let error = lock(&self.error).take();
        if let Some(error) = error {
            self.future.resolve(py, Err(error));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyValueError;

    fn event_loop(py: Python<'_>) -> Bound<'_, PyAny> {
        py.import("asyncio")
            .unwrap()
            .call_method0("new_event_loop")
            .unwrap()
    }

    #[test]
    fn completion_preserves_results_errors_and_cancellation() {
        Python::initialize();
        Python::attach(|py| {
            let event_loop = event_loop(py);
            for outcome in ["result", "error", "cancelled"] {
                let object = event_loop.call_method0("create_future").unwrap();
                let future = PyFuture::from_bound(object.clone()).downgrade().unwrap();
                assert!(!future.is_done(py).unwrap());
                assert!(future.event_loop(py).unwrap().unwrap().is(&event_loop));
                match outcome {
                    "result" => future.resolve(py, Ok(py.None())),
                    "error" => future.resolve(py, Err(PyValueError::new_err("failed"))),
                    _ => {
                        object.call_method0("cancel").unwrap();
                    }
                }
                assert!(future.is_done(py).unwrap());
                // A late completion must not overwrite any terminal state.
                future.resolve(
                    py,
                    Ok("late".into_pyobject(py).unwrap().into_any().unbind()),
                );
                match outcome {
                    "result" => assert!(object.call_method0("result").unwrap().is_none()),
                    "error" => assert!(
                        object
                            .call_method0("result")
                            .unwrap_err()
                            .is_instance_of::<PyValueError>(py)
                    ),
                    _ => assert!(
                        object
                            .call_method0("cancelled")
                            .unwrap()
                            .is_truthy()
                            .unwrap()
                    ),
                }
            }
            event_loop.call_method0("close").unwrap();
        });
    }

    #[test]
    fn bound_and_upgraded_handles_keep_the_future_alive() {
        Python::initialize();
        Python::attach(|py| {
            let event_loop = event_loop(py);
            let future = PyFuture::from_bound(event_loop.call_method0("create_future").unwrap());
            let weak = future.downgrade().unwrap();
            let upgraded = weak.upgrade(py).unwrap();
            drop(future);
            assert!(weak.upgrade(py).is_some());
            upgraded.resolve(Ok(py.None()));
            assert!(weak.is_done(py).unwrap());
            drop(upgraded);
            assert!(weak.upgrade(py).is_none());
            event_loop.call_method0("close").unwrap();
        });
    }

    #[test]
    fn abandoned_future_is_done_and_is_not_kept_alive() {
        Python::initialize();
        Python::attach(|py| {
            let event_loop = event_loop(py);
            let object = event_loop.call_method0("create_future").unwrap();
            let future = PyFuture::from_bound(object.clone()).downgrade().unwrap();
            drop(object);
            assert!(future.is_done(py).unwrap());
            assert!(future.event_loop(py).unwrap().is_none());
            future.resolve(py, Ok(py.None()));
            future.fail_soon(py, PyValueError::new_err("abandoned"));
            event_loop.call_method0("close").unwrap();
        });
    }

    #[test]
    fn scheduled_failure_is_delivered_on_the_event_loop() {
        Python::initialize();
        Python::attach(|py| {
            let event_loop = event_loop(py);
            let object = event_loop.call_method0("create_future").unwrap();
            let future = PyFuture::from_bound(object.clone()).downgrade().unwrap();
            future.fail_soon(py, PyValueError::new_err("closed"));
            assert!(!future.is_done(py).unwrap());
            let error = event_loop
                .call_method1("run_until_complete", (&object,))
                .unwrap_err();
            assert!(error.is_instance_of::<PyValueError>(py));
            assert_eq!(error.value(py).str().unwrap().to_str().unwrap(), "closed");
            event_loop.call_method0("close").unwrap();
        });
    }
}
