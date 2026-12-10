//! A cell that lends its value out exclusively and remembers who holds it.

use super::lock;
use std::{
    mem,
    ops::{Deref, DerefMut},
    sync::{Arc, Condvar, Mutex, MutexGuard},
};

/// Lends a value out exclusively, also across threads and `await` points.
///
/// Each borrow records a holder of type `H`, so that a failed borrow can tell
/// who has the value. Once closed, the cell refuses to lend the value again.
pub(super) struct LendCell<T, H> {
    slot: Mutex<Slot<T, H>>,
    /// Notified when a [`Lent`] returns the value.
    returned: Condvar,
}

struct Slot<T, H> {
    value: Value<T, H>,
    closed: bool,
}

enum Value<T, H> {
    Here(T),
    Lent(Option<H>),
    /// Taken by [`LendCell::take_when_returned`].
    Gone,
}

/// Why [`LendCell::try_borrow`] failed.
pub(super) enum BorrowError<H> {
    Closed,
    /// The value is lent out, to this holder.
    Lent(Option<H>),
}

impl<T, H: Clone> LendCell<T, H> {
    pub(super) fn new(value: T) -> Self {
        Self {
            slot: Mutex::new(Slot {
                value: Value::Here(value),
                closed: false,
            }),
            returned: Condvar::new(),
        }
    }

    /// Lends the value to `holder` until the returned [`Lent`] is dropped.
    pub(super) fn try_borrow(
        self: &Arc<Self>,
        holder: Option<H>,
    ) -> Result<Lent<T, H>, BorrowError<H>> {
        let mut slot = self.lock();
        if slot.closed {
            return Err(BorrowError::Closed);
        }
        if let Value::Lent(current) = &slot.value {
            return Err(BorrowError::Lent(current.clone()));
        }
        let Value::Here(value) = mem::replace(&mut slot.value, Value::Lent(holder)) else {
            unreachable!("gone only once closed");
        };
        Ok(Lent {
            cell: Arc::clone(self),
            value: Some(value),
        })
    }

    /// Refuses further borrows. Returns false if it was closed already.
    pub(super) fn close(&self) -> bool {
        !mem::replace(&mut self.lock().closed, true)
    }

    /// The holder the value is lent to, if any.
    pub(super) fn holder(&self) -> Option<H> {
        match &self.lock().value {
            Value::Lent(holder) => holder.clone(),
            Value::Here(_) | Value::Gone => None,
        }
    }

    /// Closes the cell, waits until the value is returned, then takes it out.
    /// Returns `None` if the value was already taken.
    pub(super) fn take_when_returned(&self) -> Option<T> {
        let mut slot = self.lock();
        slot.closed = true;
        while let Value::Lent(_) = slot.value {
            slot = self
                .returned
                .wait(slot)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        match mem::replace(&mut slot.value, Value::Gone) {
            Value::Here(value) => Some(value),
            Value::Lent(_) | Value::Gone => None,
        }
    }

    /// Waits for the identified holder to return the value without taking it.
    /// A subsequent borrow by another holder does not extend the wait.
    pub(super) fn wait_until_returned_by(&self, is_holder: impl Fn(&H) -> bool) {
        let mut slot = self.lock();
        while let Value::Lent(Some(holder)) = &slot.value
            && is_holder(holder)
        {
            slot = self
                .returned
                .wait(slot)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Locks the slot. It is held only briefly.
    fn lock(&self) -> MutexGuard<'_, Slot<T, H>> {
        lock(&self.slot)
    }
}

/// The value lent out by a [`LendCell`]. Dropping it returns the value, also on
/// a panic.
pub(super) struct Lent<T, H> {
    cell: Arc<LendCell<T, H>>,
    /// `Some` until dropped.
    value: Option<T>,
}

impl<T, H> Deref for Lent<T, H> {
    type Target = T;

    fn deref(&self) -> &T {
        self.value.as_ref().expect("lent until dropped")
    }
}

impl<T, H> DerefMut for Lent<T, H> {
    fn deref_mut(&mut self) -> &mut T {
        self.value.as_mut().expect("lent until dropped")
    }
}

impl<T, H> Drop for Lent<T, H> {
    fn drop(&mut self) {
        let mut slot = lock(&self.cell.slot);
        if let Some(value) = self.value.take() {
            slot.value = Value::Here(value);
        }
        drop(slot);
        self.cell.returned.notify_all();
    }
}
