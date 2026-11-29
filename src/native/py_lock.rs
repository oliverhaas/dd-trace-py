//! Borrow helpers for mutable pyclasses that Python code shares between threads.
//!
//! PyO3 guards a mutable pyclass with a borrow flag. With the GIL, two threads do not
//! hold a borrow at the same time, as long as the code between borrow and release does
//! not release the GIL. On a free-threaded build they can, and the second borrow fails
//! with "Already borrowed". [`with_ref`] and [`with_mut`] make the second thread wait
//! instead:
//!
//! - The borrow is taken inside the object's critical section, so concurrent callers
//!   queue on the per-object `PyMutex`.
//! - CPython suspends a critical section when its thread blocks inside it (for example
//!   on another object's lock). The suspended thread still holds the PyO3 borrow. A
//!   caller that then fails to borrow retries until that thread releases it.
//! - A thread that already holds the borrow (re-entry from a finalizer or callback)
//!   gets the borrow error at once, as it does with the GIL.
//!
//! With the GIL these helpers are a plain `try_borrow`/`try_borrow_mut`.
//!
//! Callers must not nest helper calls on different objects: copy what is needed out of
//! one object before borrowing the next. Two threads that nest in opposite order would
//! each hold the borrow the other one retries on. Return replaced Python references
//! from the closure and drop them after the helper returns, because dropping them can
//! run Python finalizers.
//!
//! [`dict_snapshot`] and [`del_item_ignoring_missing`] cover Python dicts that several
//! threads change.

use std::borrow::Cow;

use pyo3::{
    exceptions::PyKeyError,
    pyclass::{boolean_struct::False, PyClassGuard, PyClassGuardMut},
    types::{PyDict, PyDictMethods},
    Bound, PyClass, PyResult,
};

/// Return a dict that Rust can iterate while other threads change `dict`.
///
/// PyO3 panics when a dict changes size during iteration. On free-threaded builds another
/// thread can resize `dict` at any point of the loop, so this is a copy. With the GIL it
/// is `dict` itself.
#[inline(always)]
pub(crate) fn dict_snapshot<'a, 'py>(
    dict: &'a Bound<'py, PyDict>,
) -> PyResult<Cow<'a, Bound<'py, PyDict>>> {
    #[cfg(not(Py_GIL_DISABLED))]
    {
        Ok(Cow::Borrowed(dict))
    }
    #[cfg(Py_GIL_DISABLED)]
    {
        dict.copy().map(Cow::Owned)
    }
}

/// Delete `key` from `dict`, treating a missing key as already deleted.
///
/// On free-threaded builds another thread can delete the key between a membership check
/// and this call.
#[inline(always)]
pub(crate) fn del_item_ignoring_missing(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<()> {
    match dict.del_item(key) {
        Err(err) if err.is_instance_of::<PyKeyError>(dict.py()) => Ok(()),
        result => result,
    }
}

/// Run `f` with a shared borrow of `obj`.
#[inline(always)]
pub(crate) fn with_ref<T: PyClass, R>(obj: &Bound<'_, T>, f: impl FnOnce(&T) -> R) -> PyResult<R> {
    #[cfg(not(Py_GIL_DISABLED))]
    {
        Ok(f(&*PyClassGuard::try_from(obj)?))
    }
    #[cfg(Py_GIL_DISABLED)]
    {
        free_threaded::locked(obj, || PyClassGuard::try_from(obj), |guard| f(&guard))
    }
}

/// Run `f` with an exclusive borrow of `obj`.
#[inline(always)]
pub(crate) fn with_mut<T: PyClass<Frozen = False>, R>(
    obj: &Bound<'_, T>,
    f: impl FnOnce(&mut T) -> R,
) -> PyResult<R> {
    #[cfg(not(Py_GIL_DISABLED))]
    {
        Ok(f(&mut *PyClassGuardMut::try_from(obj)?))
    }
    #[cfg(Py_GIL_DISABLED)]
    {
        free_threaded::locked(
            obj,
            || PyClassGuardMut::try_from(obj),
            |mut guard| f(&mut guard),
        )
    }
}

#[cfg(Py_GIL_DISABLED)]
mod free_threaded {
    use pyo3::{sync::critical_section::with_critical_section, Bound, PyClass, PyErr, PyResult};
    use std::cell::RefCell;
    use std::time::{Duration, Instant};

    /// Give up and report the borrow error after retrying for this long.
    ///
    /// Reaching it means the holder does not release the borrow. Either two threads nest
    /// borrows in opposite order, or the holder thread did not survive a fork.
    const MAX_WAIT: Duration = Duration::from_secs(10);

    /// Retries that only yield, for a holder that releases the borrow soon.
    const YIELD_RETRIES: u32 = 100;

    /// Pause between later retries, so that a long wait does not keep a core busy.
    const RETRY_PAUSE: Duration = Duration::from_millis(1);

    thread_local! {
        /// Objects this thread holds a borrow on through these helpers.
        ///
        /// A thread destroys the list when it exits. Code that runs later, such as an
        /// exit handler, finds no list and is treated as holding nothing.
        static HELD: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    struct Held(usize);

    impl Held {
        fn new(ptr: usize) -> Self {
            let _ = HELD.try_with(|held| held.borrow_mut().push(ptr));
            Held(ptr)
        }
    }

    impl Drop for Held {
        fn drop(&mut self) {
            let _ = HELD.try_with(|held| {
                let mut held = held.borrow_mut();
                if let Some(pos) = held.iter().rposition(|&ptr| ptr == self.0) {
                    held.remove(pos);
                }
            });
        }
    }

    fn held_by_this_thread(ptr: usize) -> bool {
        HELD.try_with(|held| held.borrow().contains(&ptr))
            .unwrap_or(false)
    }

    pub(super) fn locked<T, G, E, R>(
        obj: &Bound<'_, T>,
        borrow: impl Fn() -> Result<G, E>,
        f: impl FnOnce(G) -> R,
    ) -> PyResult<R>
    where
        T: PyClass,
        E: Into<PyErr>,
    {
        let ptr = obj.as_ptr() as usize;
        let mut f = Some(f);
        let mut started: Option<Instant> = None;
        let mut retries = 0u32;
        loop {
            let attempt = with_critical_section(obj.as_any(), || {
                borrow().map(|guard| {
                    let _held = Held::new(ptr);
                    // `f` is only taken on the attempt that got the borrow.
                    (f.take().expect("closure already ran"))(guard)
                })
            });
            let err = match attempt {
                Ok(value) => return Ok(value),
                Err(err) => err,
            };
            // A borrow that this thread holds is not released by waiting.
            if held_by_this_thread(ptr)
                || started.get_or_insert_with(Instant::now).elapsed() > MAX_WAIT
            {
                return Err(err.into());
            }
            // Another thread holds the borrow while its critical section is suspended.
            // Detach so a stop-the-world pause can proceed.
            retries = retries.saturating_add(1);
            obj.py().detach(|| {
                if retries <= YIELD_RETRIES {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(RETRY_PAUSE);
                }
            });
        }
    }
}
