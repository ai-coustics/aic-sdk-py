//! Runs Rust futures as tasks on their Python event loops.
//!
//! A task owns a Rust future and polls it on the event loop thread. Each
//! operation produces its own Python result. For stream processing, the SDK
//! callback wakes the future when the enhancer finishes the block. The waker
//! queues the task for the notifier thread without touching Python. The notifier
//! groups tasks by event loop and schedules a
//! [`PollTasks`] callback with `call_soon_threadsafe` for each group. The callback
//! polls the Rust futures again and resolves the asyncio futures on their loop.
//!
//! This was measured to be faster than a Tokio task per call
//! (`future_into_py`), which attaches a runtime worker for each completion, and
//! than a PyO3 `async fn`, whose waker attaches in the SDK callback.

use super::{
    lend_cell::{BorrowError, LendCell, Lent},
    lock,
    py_future::{PyFuture, WeakPyFuture},
};
use pyo3::{intern, prelude::*};
use std::{
    future::Future,
    mem::{self, DropGuard},
    pin::Pin,
    sync::{Arc, Condvar, Mutex, OnceLock, Weak},
    task::{Context, Poll, Wake, Waker},
    thread::{self, JoinHandle},
};

/// Polled without holding the task's state lock, so it may attach to Python.
type TaskFuture = Pin<Box<dyn Future<Output = PyResult<Py<PyAny>>> + Send>>;

/// Why a task-aware borrow failed. Callers provide object-specific exceptions.
#[derive(Debug)]
pub(super) enum TaskBorrowError {
    Closed,
    SyncBusy,
    AsyncBusy,
    Python(PyErr),
}

impl<T: Send> LendCell<T, Weak<Task>> {
    /// Borrows the value until the returned guard is dropped.
    ///
    /// If a task whose Python future is done or abandoned still holds the
    /// value, drops its Rust future and retries. Other overlapping calls fail.
    /// A synchronous caller passes `None`; an async caller supplies its task.
    pub(super) fn borrow_for_task(
        self: &Arc<Self>,
        py: Python<'_>,
        task: Option<&Arc<Task>>,
    ) -> Result<Lent<T, Weak<Task>>, TaskBorrowError> {
        loop {
            let current = match self.try_borrow(task.map(Arc::downgrade)) {
                Ok(value) => return Ok(value),
                Err(BorrowError::Closed) => return Err(TaskBorrowError::Closed),
                Err(BorrowError::Lent(None)) => return Err(TaskBorrowError::SyncBusy),
                Err(BorrowError::Lent(Some(current))) => current.upgrade(),
            };
            if let Some(current) = current
                && current
                    .py_future
                    .is_done(py)
                    .map_err(TaskBorrowError::Python)?
            {
                current.cancel_future();
                let current = Arc::downgrade(&current);
                py.detach(|| self.wait_until_returned_by(|holder| holder.ptr_eq(&current)));
            } else {
                return Err(TaskBorrowError::AsyncBusy);
            }
        }
    }
}

/// One Rust future, polled on its Python event loop.
///
/// The asyncio future owns the task through its done callback, and the task
/// refers back to it weakly. The waker, the notifier queue and the stream's
/// `LendCell` hold it weakly too. [`PollTasks`] keeps it alive while scheduled on the event loop.
pub(super) struct Task {
    py_future: WeakPyFuture,
    waker: Waker,
    state: Mutex<TaskState>,
}

enum TaskState {
    Preparing { cancelled: bool },
    Ready(TaskFuture),
    Polling { cancelled: bool, repoll: bool },
    Finished,
}

/// A pending SDK submission can outlive the asyncio future.
struct TaskWaker(Weak<Task>);

impl Wake for TaskWaker {
    /// Runs in the SDK callback, on the thread running the batch, so it must
    /// not wait for the GIL.
    fn wake(self: Arc<Self>) {
        notifier().push(self.0.clone());
    }
}

impl Task {
    /// Creates a task on the running event loop, prepares and polls its Rust
    /// future, and returns the Python future. The operation creates its own
    /// Python result and may attach to Python while being polled.
    pub(super) fn spawn<F>(
        py: Python<'_>,
        prepare: impl FnOnce(&Arc<Self>) -> PyResult<F>,
    ) -> PyResult<Bound<'_, PyAny>>
    where
        F: Future<Output = PyResult<Py<PyAny>>> + Send + 'static,
    {
        let py_future = PyFuture::new(py)?;
        let weak_future = py_future.downgrade()?;

        let task = Arc::new_cyclic(|task| Self {
            py_future: weak_future,
            waker: Waker::from(Arc::new(TaskWaker(task.clone()))),
            state: Mutex::new(TaskState::Preparing { cancelled: false }),
        });

        py_future.add_done_callback(DropIfCancelled(Arc::clone(&task)))?;

        // Preparation can lend a value to the task. Remember a concurrent
        // cancellation even before the future that owns that value is installed.
        let preparing = DropGuard::new(&task, |task| {
            let mut state = lock(&task.state);
            *state = TaskState::Finished;
        });

        let future = Box::pin(prepare(&task)?);
        task.install(future);

        DropGuard::dismiss(preparing);

        // Starts the notifier here rather than in the SDK callback that wakes the task.
        notifier();
        task.poll(py);
        Ok(py_future.into_bound())
    }

    /// Installs the prepared future unless cancellation was requested.
    fn install(&self, future: TaskFuture) {
        let mut state = lock(&self.state);
        if matches!(*state, TaskState::Preparing { cancelled: false }) {
            *state = TaskState::Ready(future);
        } else {
            *state = TaskState::Finished;
            drop(state);
            drop(future);
        }
    }

    /// Requests cancellation. An idle future is dropped immediately; a future
    /// being prepared or polled is dropped by its owner when that operation returns.
    /// Never waits for a poll, and never drops a future while holding the lock.
    pub(super) fn cancel_future(&self) {
        let future = {
            let mut state = lock(&self.state);
            match &mut *state {
                TaskState::Preparing { cancelled } | TaskState::Polling { cancelled, .. } => {
                    *cancelled = true;
                    None
                }
                TaskState::Ready(_) => {
                    let TaskState::Ready(future) = mem::replace(&mut *state, TaskState::Finished)
                    else {
                        unreachable!();
                    };
                    Some(future)
                }
                TaskState::Finished => None,
            }
        };
        drop(future);
    }

    /// Polls the Rust future on the event loop thread, and resolves the
    /// asyncio future once it is ready.
    fn poll(&self, py: Python<'_>) {
        match self.py_future.is_done(py) {
            Ok(false) => {}
            Ok(true) => return self.cancel_future(),
            Err(error) => {
                self.cancel_future();
                error.write_unraisable(py, None);
                return;
            }
        }

        let result = py.detach(|| self.poll_future());

        if let Some(result) = result {
            self.py_future.resolve(py, result);
        }
    }

    /// Owns the future while polling; cancellation only updates the state.
    fn poll_future(&self) -> Option<PyResult<Py<PyAny>>> {
        let mut state = lock(&self.state);
        if let TaskState::Polling { repoll, .. } = &mut *state {
            // Preserve a wake delivered by a concurrent or reentrant callback.
            *repoll = true;
            return None;
        }

        if !matches!(*state, TaskState::Ready(_)) {
            return None;
        }

        let TaskState::Ready(future) = mem::replace(
            &mut *state,
            TaskState::Polling {
                cancelled: false,
                repoll: false,
            },
        ) else {
            unreachable!();
        };

        // Polling may attach to Python and reenter this task through callbacks.
        // Release the lock to avoid deadlocks and allow concurrent cancellation;
        // the Polling state prevents another caller from polling the same future.
        drop(state);

        let mut future = DropGuard::new(future, |future| {
            *lock(&self.state) = TaskState::Finished;
            drop(future);
        });

        let result = future.as_mut().poll(&mut Context::from_waker(&self.waker));

        // Check for cancellation or a repoll request made while the lock was released.
        let mut state = lock(&self.state);
        let TaskState::Polling { cancelled, repoll } = *state else {
            unreachable!();
        };

        if cancelled {
            drop(state);
            return None;
        }

        match result {
            Poll::Ready(result) => {
                drop(state);
                Some(result)
            }
            Poll::Pending => {
                *state = TaskState::Ready(DropGuard::dismiss(future));
                drop(state);
                if repoll {
                    self.waker.wake_by_ref();
                }
                None
            }
        }
    }

    /// Fails the asyncio future with `error`, on its event loop.
    pub(super) fn fail_soon(&self, py: Python<'_>, error: PyErr) {
        self.py_future.fail_soon(py, error);
    }
}

/// Requests cancellation of the Rust future when the Python future is cancelled.
#[pyclass(frozen)]
struct DropIfCancelled(Arc<Task>);

#[pymethods]
impl DropIfCancelled {
    fn __call__(&self, future: &Bound<'_, PyAny>) -> PyResult<()> {
        if future
            .call_method0(intern!(future.py(), "cancelled"))?
            .is_truthy()?
        {
            self.0.cancel_future();
        }
        Ok(())
    }
}

/// Woken tasks of one event loop, polled by calling this on the loop.
#[pyclass(frozen)]
struct PollTasks(Mutex<Vec<Arc<Task>>>);

#[pymethods]
impl PollTasks {
    fn __call__(&self, py: Python<'_>) {
        let tasks = mem::take(&mut *lock(&self.0));
        for task in tasks {
            task.poll(py);
        }
    }
}

impl Drop for PollTasks {
    fn drop(&mut self) {
        // A closed loop can reject scheduling or discard an already queued callback.
        for task in mem::take(&mut *lock(&self.0)) {
            task.cancel_future();
        }
    }
}

/// Hands woken tasks from SDK callbacks to the notifier thread.
struct Notifier {
    queue: Mutex<Queue>,
    wakeup: Condvar,
    /// `None` once joined, or if the interpreter was already shutting down.
    thread: Mutex<Option<JoinHandle<()>>>,
}

struct Queue {
    tasks: Vec<Weak<Task>>,
    /// Set at interpreter exit. The notifier thread returns, and tasks woken
    /// afterwards are dropped.
    stopped: bool,
}

static NOTIFIER: OnceLock<Notifier> = OnceLock::new();

/// Returns the notifier, starting its thread on first use.
fn notifier() -> &'static Notifier {
    NOTIFIER.get_or_init(|| Notifier {
        queue: Mutex::new(Queue {
            tasks: Vec::new(),
            stopped: false,
        }),
        wakeup: Condvar::new(),
        thread: Mutex::new((!crate::shutting_down()).then(|| {
            thread::Builder::new()
                .name("aic-sdk-notifier".into())
                // Spawned before `NOTIFIER` is set, so `get()` could see none yet.
                .spawn(|| NOTIFIER.wait().run())
                .expect("failed to spawn the notifier thread")
        })),
    })
}

impl Notifier {
    fn push(&self, task: Weak<Task>) {
        let mut queue = lock(&self.queue);
        if !queue.stopped {
            queue.tasks.push(task);
            self.wakeup.notify_one();
        }
    }

    /// Hands woken tasks to their event loops until stopped.
    ///
    /// Stays attached to Python and only detaches while it waits: attaching
    /// a thread that Python did not create makes a new thread state each
    /// time, which is slow, especially on free-threaded builds.
    fn run(&self) {
        Python::attach(|py| {
            while let Some(tasks) = py.detach(|| self.next_tasks()) {
                let mut loops: Vec<(Bound<'_, PyAny>, Vec<Arc<Task>>)> = Vec::new();
                for task in tasks.iter().filter_map(Weak::upgrade) {
                    let Ok(Some(loop_for_task)) = task.py_future.event_loop(py) else {
                        task.cancel_future();
                        continue;
                    };

                    match loops
                        .iter_mut()
                        .find(|(event_loop, _)| event_loop.is(&loop_for_task))
                    {
                        Some((_, tasks)) => tasks.push(task),
                        None => loops.push((loop_for_task, vec![task])),
                    }
                }

                // One callback per event loop, not per task: a batch wakes
                // many streams at once.
                for (event_loop, tasks) in loops {
                    let poll_tasks = PollTasks(Mutex::new(tasks));
                    let _ =
                        event_loop.call_method1(intern!(py, "call_soon_threadsafe"), (poll_tasks,));
                }
            }
        });
    }

    /// Waits for woken tasks, or returns `None` once stopped.
    fn next_tasks(&self) -> Option<Vec<Weak<Task>>> {
        let mut queue = lock(&self.queue);
        loop {
            if queue.stopped {
                return None;
            }
            if !queue.tasks.is_empty() {
                return Some(mem::take(&mut queue.tasks));
            }
            queue = self
                .wakeup
                .wait(queue)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn stop(&self) {
        let mut queue = lock(&self.queue);
        queue.stopped = true;
        queue.tasks.clear();
        self.wakeup.notify_one();
    }
}

/// Stops and joins the notifier thread, if it was started. Tasks woken
/// afterwards are not resolved anymore.
pub(crate) fn stop_notifier(py: Python<'_>) {
    // Not `get()`: this waits for a concurrent first use to store the thread.
    let notifier = notifier();
    notifier.stop();
    let thread = lock(&notifier.thread).take();
    if let Some(thread) = thread {
        py.detach(|| {
            let _ = thread.join();
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        future::poll_fn,
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        time::Duration,
    };

    const TIMEOUT: Duration = Duration::from_secs(5);

    fn task(py: Python<'_>) -> (Arc<Task>, Py<PyAny>) {
        let event_loop = py
            .import("asyncio")
            .unwrap()
            .call_method0("new_event_loop")
            .unwrap();
        let future = event_loop.call_method0("create_future").unwrap();
        event_loop.call_method0("close").unwrap();
        let task = Arc::new(Task {
            py_future: PyFuture::from_bound(future.clone()).downgrade().unwrap(),
            waker: Waker::noop().clone(),
            state: Mutex::new(TaskState::Preparing { cancelled: false }),
        });
        (task, future.unbind())
    }

    #[test]
    fn result_conversion_can_reenter_task_and_borrow_returned_value() {
        Python::initialize();
        Python::attach(|py| {
            let (task, py_future) = task(py);
            let cell = Arc::new(LendCell::new(42_i32));
            let lent = cell.try_borrow(Some(Arc::downgrade(&task))).ok().unwrap();
            let task_ref = Arc::downgrade(&task);
            let cell_ref = Arc::clone(&cell);
            task.install(Box::pin(async move {
                let value = *lent;
                drop(lent);
                Python::attach(|py| {
                    let task = task_ref.upgrade().unwrap();
                    assert!(task.state.try_lock().is_ok());
                    // A reentrant poll must not take or lose the in-progress future.
                    assert!(task.poll_future().is_none());
                    assert_eq!(*cell_ref.borrow_for_task(py, None).unwrap(), value);
                    Ok(value.into_pyobject(py).unwrap().into_any().unbind())
                })
            }));
            task.poll(py);
            assert_eq!(
                py_future
                    .bind(py)
                    .call_method0("result")
                    .unwrap()
                    .extract::<i32>()
                    .unwrap(),
                42
            );
            assert!(matches!(*lock(&task.state), TaskState::Finished));
        });
    }

    #[test]
    fn cancellation_during_preparation_discards_future_without_polling() {
        Python::initialize();
        Python::attach(|py| {
            let (task, _py_future) = task(py);
            let cell = Arc::new(LendCell::new(()));
            let lent = cell.try_borrow(Some(Arc::downgrade(&task))).ok().unwrap();
            task.cancel_future();
            task.install(Box::pin(async move {
                let _lent = lent;
                panic!("a cancelled preparation must not be polled");
            }));
            assert!(task.poll_future().is_none());
            assert!(cell.try_borrow(None).is_ok());
        });
    }

    #[test]
    fn cancellation_during_poll_returns_value_for_borrow_or_close() {
        Python::initialize();
        for (ready, close) in [(false, false), (true, false), (false, true), (true, true)] {
            Python::attach(|py| {
                let (task, py_future) = task(py);
                let cell = Arc::new(LendCell::new(42_i32));
                let lent = cell.try_borrow(Some(Arc::downgrade(&task))).ok().unwrap();
                let (started_tx, started_rx) = mpsc::channel();
                let (resume_tx, resume_rx) = mpsc::channel();
                task.install(Box::pin(poll_fn(move |_| {
                    assert_eq!(*lent, 42);
                    started_tx.send(()).unwrap();
                    resume_rx.recv_timeout(TIMEOUT).unwrap();
                    // This attachment can only complete when the borrowing caller
                    // releases the GIL while waiting for the lent value.
                    Python::attach(|py| {
                        if ready {
                            Poll::Ready(Ok(py.None()))
                        } else {
                            Poll::Pending
                        }
                    })
                })));
                let polling_task = Arc::clone(&task);
                let worker = thread::spawn(move || polling_task.poll_future());
                started_rx.recv_timeout(TIMEOUT).unwrap();
                py_future.bind(py).call_method0("cancel").unwrap();
                task.cancel_future();
                assert!(matches!(
                    *lock(&task.state),
                    TaskState::Polling {
                        cancelled: true,
                        ..
                    }
                ));
                resume_tx.send(()).unwrap();
                if close {
                    cell.close();
                    assert_eq!(py.detach(|| cell.take_when_returned()), Some(42));
                } else {
                    let borrowed = cell.borrow_for_task(py, None).unwrap();
                    assert_eq!(*borrowed, 42);
                }
                assert!(py.detach(|| worker.join().unwrap()).is_none());
                assert!(matches!(*lock(&task.state), TaskState::Finished));
            });
        }
    }

    #[test]
    fn reentrant_cancellation_during_python_conversion_does_not_deadlock() {
        Python::initialize();
        Python::attach(|py| {
            let (task, py_future) = task(py);
            let task_ref = Arc::downgrade(&task);
            let future_ref = py_future.clone_ref(py);
            task.install(Box::pin(async move {
                Python::attach(|py| {
                    future_ref.bind(py).call_method0("cancel")?;
                    task_ref.upgrade().unwrap().cancel_future();
                    Ok(py.None())
                })
            }));
            task.poll(py);
            assert!(
                py_future
                    .bind(py)
                    .call_method0("cancelled")
                    .unwrap()
                    .is_truthy()
                    .unwrap()
            );
            assert!(matches!(*lock(&task.state), TaskState::Finished));
        });
    }

    #[test]
    fn idle_cancellation_drops_future_outside_state_lock() {
        struct OnDrop(Weak<Task>);
        impl Drop for OnDrop {
            fn drop(&mut self) {
                assert!(self.0.upgrade().unwrap().state.try_lock().is_ok());
            }
        }

        Python::initialize();
        Python::attach(|py| {
            let (task, _py_future) = task(py);
            let on_drop = OnDrop(Arc::downgrade(&task));
            task.install(Box::pin(async move {
                let _on_drop = on_drop;
                std::future::pending::<PyResult<Py<PyAny>>>().await
            }));
            assert!(task.poll_future().is_none());
            task.cancel_future();
            assert!(matches!(*lock(&task.state), TaskState::Finished));
        });
    }

    #[test]
    fn overlapping_poll_preserves_wakeup_for_pending_future() {
        struct CountWake(AtomicUsize);
        impl Wake for CountWake {
            fn wake(self: Arc<Self>) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        Python::initialize();
        Python::attach(|py| {
            let (mut task, _py_future) = task(py);
            let wakes = Arc::new(CountWake(AtomicUsize::new(0)));
            Arc::get_mut(&mut task).unwrap().waker = Waker::from(Arc::clone(&wakes));
            let task_ref = Arc::downgrade(&task);
            let mut first_poll = true;
            task.install(Box::pin(poll_fn(move |_| {
                if first_poll {
                    first_poll = false;
                    assert!(task_ref.upgrade().unwrap().poll_future().is_none());
                    Poll::Pending
                } else {
                    Python::attach(|py| Poll::Ready(Ok(py.None())))
                }
            })));
            assert!(py.detach(|| task.poll_future()).is_none());
            assert_eq!(wakes.0.load(Ordering::Relaxed), 1);
            assert!(py.detach(|| task.poll_future()).unwrap().is_ok());
        });
    }

    #[test]
    fn spawn_delivers_python_results_and_conversion_errors() {
        #[pyfunction]
        fn check_failed_preparation(py: Python<'_>) {
            for panic in [false, true] {
                let mut prepared = None;
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    Task::spawn::<std::future::Ready<PyResult<Py<PyAny>>>>(py, |task| {
                        prepared = Some(Arc::clone(task));
                        if panic {
                            panic!("preparation panicked");
                        }
                        Err(pyo3::exceptions::PyValueError::new_err(
                            "preparation failed",
                        ))
                    })
                }));
                if panic {
                    assert!(result.is_err());
                } else {
                    assert!(
                        result
                            .unwrap()
                            .unwrap_err()
                            .is_instance_of::<pyo3::exceptions::PyValueError>(py)
                    );
                }
                assert!(matches!(
                    *lock(&prepared.unwrap().state),
                    TaskState::Finished
                ));
            }
        }

        #[pyfunction]
        fn start(py: Python<'_>, fail: bool) -> PyResult<Bound<'_, PyAny>> {
            Task::spawn(py, |_| {
                Ok(async move {
                    let mut first_poll = true;
                    poll_fn(move |context| {
                        if first_poll {
                            first_poll = false;
                            let waker = context.waker().clone();
                            thread::spawn(move || waker.wake());
                            Poll::Pending
                        } else {
                            Poll::Ready(())
                        }
                    })
                    .await;
                    Python::attach(|py| {
                        if fail {
                            Err(pyo3::exceptions::PyValueError::new_err("conversion failed"))
                        } else {
                            Ok("processed".into_pyobject(py)?.into_any().unbind())
                        }
                    })
                })
            })
        }

        Python::initialize();
        Python::attach(|py| {
            let globals = pyo3::types::PyDict::new(py);
            globals
                .set_item("start", wrap_pyfunction!(start, py).unwrap())
                .unwrap();
            globals
                .set_item(
                    "check_failed_preparation",
                    wrap_pyfunction!(check_failed_preparation, py).unwrap(),
                )
                .unwrap();
            py.run(
                c"
import asyncio

async def check():
    check_failed_preparation()
    assert await asyncio.wait_for(start(False), 5) == 'processed'
    try:
        await asyncio.wait_for(start(True), 5)
    except ValueError as error:
        assert str(error) == 'conversion failed'
    else:
        raise AssertionError('missing conversion error')

asyncio.run(check())
",
                Some(&globals),
                None,
            )
            .unwrap();
        });
    }

    #[test]
    fn panicking_poll_returns_value_and_finishes_task() {
        Python::initialize();
        Python::attach(|py| {
            let (task, _py_future) = task(py);
            let cell = Arc::new(LendCell::new(()));
            let lent = cell.try_borrow(Some(Arc::downgrade(&task))).ok().unwrap();
            task.install(Box::pin(async move {
                let _lent = lent;
                panic!("poll failed");
            }));
            let result =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| task.poll_future()));
            assert!(result.is_err());
            assert!(matches!(*lock(&task.state), TaskState::Finished));
            assert!(cell.try_borrow(None).is_ok());
        });
    }
}
