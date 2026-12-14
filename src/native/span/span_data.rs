use pyo3::{
    exceptions::PyTypeError,
    types::{
        PyAnyMethods as _, PyBool, PyBytes, PyBytesMethods as _, PyDict, PyDictMethods as _,
        PyFloat, PyFloatMethods as _, PyList, PyListMethods as _, PyMapping, PyMappingMethods as _,
        PyString, PyStringMethods as _, PyTuple,
    },
    Bound, IntoPyObject as _, Py, PyAny, PyResult, Python,
};

use super::attributes::{AttrKey, AttributeMap, AttributeValue};
use crate::context::Context;
use crate::ddtrace_utils::flatten_key_value_vec as flatten_key_value_vec_fn;
use crate::py_lock::{dict_snapshot, with_mut, with_ref};
use crate::py_string::{Bytes, PyBackedString, PyTraceData};
use libdd_trace_utils::span::{
    v04::{
        AttributeAnyValue, AttributeArrayValue, SpanEvent as NativeSpanEvent,
        SpanLink as NativeSpanLink,
    },
    SpanText as _,
};

use super::span_link::SPAN_LINK_FLAGS_PRESENT;
use super::utils::{
    extract_backed_string_or_default, extract_backed_string_or_none, extract_i32_or_default,
    extract_i64_or_default, extract_time_unix_nano, wall_clock_ns,
};
use super::{SpanEvent, SpanLink};

const SAMPLING_DECISION_TRACE_TAG_KEY: &str = "_dd.p.dm";
const MANUAL_SAMPLING_MECHANISM: i64 = 4;
const SAMPLING_RATE_KEYS: [&str; 3] = ["_dd.rule_psr", "_dd.agent_psr", "_dd.limit_psr"];

#[pyo3::pyclass(
    name = "SpanData",
    module = "ddtrace.internal.native._native",
    subclass
)]
#[derive(Default)]
pub struct SpanData {
    pub name: PyBackedString,
    pub service: PyBackedString,
    pub resource: PyBackedString,
    pub span_type: PyBackedString,
    pub trace_id: u128,
    pub span_id: u64,
    pub parent_id: u64,
    pub start: i64,
    /// `None` means "not finished" (duration not yet set). Internal only — the
    /// Python-facing `duration`/`duration_ns` getters surface this as `None`/seconds.
    pub duration: Option<i64>,
    pub error: i32,
    pub span_links: Vec<NativeSpanLink<PyTraceData>>,
    pub span_events: Vec<NativeSpanEvent<PyTraceData>>,
    pub span_api: PyBackedString,
    /// Unified attribute storage — source of truth for all tag/metric attributes.
    /// `meta` and `metrics` are left empty in the native span; they are materialized
    /// from this map at encode time (currently by the Python encoder via the bulk read
    /// accessors `_get_str_attributes` / `_get_numeric_attributes`).
    pub(crate) attributes: AttributeMap,
    /// Lazy Python int cache for the `trace_id` getter.
    /// Populated on first read; invalidated on every write to `trace_id`.
    /// `trace_id` is always the source of truth.
    pub _trace_id_py: Option<Py<PyAny>>,
    /// meta_struct entries, already encoded as msgpack by the Python `Span` that owns the live
    /// values. The agent spec types the field `map<string, bytes>`, so this never holds a Python
    /// object: it cannot form a reference cycle and needs no GC traversal.
    pub(crate) meta_struct: Vec<(PyBackedString, Bytes)>,
    /// The parent `Span` (a `SpanData` subclass), or `None` for a root span.
    /// Set from Python during span creation; read natively by the context
    /// provider when walking the ancestor chain in `_update_active`.
    pub _parent: Option<Py<PyAny>>,
    /// The process-local root span, or `None` when this span is the local root.
    ///
    /// This mirrors the Python-facing `_local_root` property while keeping the
    /// relationship available to native consumers without a Python slot lookup.
    pub _local_root: Option<Py<SpanData>>,
    /// The entry span for this service, or `None` when this span is the entry.
    ///
    /// Like `_local_root`, `None` represents `self` to preserve the existing
    /// Python property contract without creating a self-reference.
    pub _service_entry_span: Option<Py<SpanData>>,
    /// The parent `Context` this span was created under, or `None`.
    pub _parent_context: Option<Py<crate::context::Context>>,
    /// This span's own `Context`, built eagerly for a root span (in `__new__`, before the
    /// span is published) and lazily on first read for a child span. `None` on a child means
    /// "not yet built" — see the `context` getter.
    pub _context: Option<Py<Context>>,
}

impl SpanData {
    /// Set `trace_id` and invalidate `_trace_id_py`.
    ///
    /// **All writes to `trace_id` must go through this method** to keep `_trace_id_py`
    /// consistent. Bypassing it leaves a stale cached Python int that silently returns the
    /// old value on the next `span.trace_id` read.
    #[inline(always)]
    pub fn set_trace_id_native(&mut self, id: u128) {
        self.trace_id = id;
        self._trace_id_py = None;
    }
}

const HTTP_STATUS_CODE_KEY: &str = "http.status_code";
const W3C_PROPAGATION_STATE_KEYS: [&str; 2] = ["traceparent", "tracestate"];

/// Convert one Python key/value pair to native attribute storage.
///
/// DEV: Keep Python coercion outside a mutable SpanData borrow. Arbitrary
/// `__str__` and `__index__` implementations can start nested spans and re-enter
/// the native context provider, which needs to borrow the active SpanData.
fn extract_attribute(
    key: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
) -> Option<(AttrKey, AttributeValue)> {
    let key_str = key.cast::<PyString>().ok()?;
    let is_http_status_code = key_str.to_str().unwrap_or("") == HTTP_STATUS_CODE_KEY;
    let attr_key = AttrKey::new(key_str.clone().unbind());

    // http.status_code must always be a string in meta.
    // Fast path: typed contract is `str`, so most callers already pass a PyString.
    // Only fall back to str() for non-string inputs (e.g. an int 200).
    if is_http_status_code {
        let s = if let Ok(s) = value.cast::<PyString>() {
            s.clone()
        } else {
            value.str().ok()?
        };
        return Some((attr_key, AttributeValue::Str(s.unbind())));
    }

    // str → Str
    if let Ok(s) = value.cast::<PyString>() {
        return Some((attr_key, AttributeValue::Str(s.clone().unbind())));
    }

    // float → Float (drop NaN/Inf)
    // Check before int because some types (e.g. numpy.float64) implement __float__
    // but not __index__, so PyFloat succeeds and PyInt would fail.
    if let Ok(f) = value.cast::<PyFloat>() {
        let n = f.value();
        if n.is_nan() || n.is_infinite() {
            return None;
        }
        return Some((attr_key, AttributeValue::Float(n)));
    }

    // int (catches bool and numpy.int* via __index__) → Int.
    // extract::<i64>() succeeds for bool (True → 1, False → 0) and for any
    // type implementing __index__. Python ints that overflow i64 fall through
    // to the str() fallback below.
    if let Ok(n) = value.extract::<i64>() {
        return Some((attr_key, AttributeValue::Int(n)));
    }

    // bytes → UTF-8 decoded Str (with U+FFFD replacements for invalid sequences)
    if let Ok(b) = value.cast::<PyBytes>() {
        let decoded = String::from_utf8_lossy(b.as_bytes());
        let py_str = PyString::new(key.py(), &decoded);
        return Some((attr_key, AttributeValue::Str(py_str.unbind())));
    }

    // Fallback: str(value) — covers Python ints that overflow i64, arbitrary objects, etc.
    let s = value.str().ok()?;
    Some((attr_key, AttributeValue::Str(s.unbind())))
}

fn set_default_attribute(
    slf: &Bound<'_, SpanData>,
    key: &Bound<'_, PyAny>,
    value: &Bound<'_, PyAny>,
    excluded_keys: Option<&[&str]>,
) -> PyResult<()> {
    let Ok(key_str) = key.cast::<PyString>() else {
        return Ok(());
    };
    let Ok(key_text) = key_str.to_str() else {
        return Ok(());
    };
    if excluded_keys.is_some_and(|keys| keys.contains(&key_text)) {
        return Ok(());
    }
    if with_ref(slf, |span| span.attributes.contains_key(key_text))? {
        return Ok(());
    }
    if let Some((attr_key, attr_value)) = extract_attribute(key, value) {
        // Re-entrant coercion may have inserted the key after the check above; if so,
        // `attr_value` is discarded rather than stored. A discarded str subclass can run
        // Python finalization when its last reference is dropped, so release the SpanData
        // borrow before dropping it (same hazard as the `replaced` value in `set_attribute`).
        let discarded = with_mut(slf, |span| match span.attributes.entry(attr_key) {
            std::collections::hash_map::Entry::Occupied(_) => Some(attr_value),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(attr_value);
                None
            }
        })?;
        drop(discarded);
    }
    Ok(())
}

#[pyo3::pymethods]
impl SpanData {
    #[new]
    #[allow(unused_variables)]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        name,
        service=None,
        resource=None,
        span_type=None,
        trace_id=None,
        span_id=None,
        parent_id=None,
        start=None,
        context=None,
        on_finish=None,    // placeholder for Span.__init__ positional arg
        span_api=None,
        *args,
        **kwargs
    ))]
    pub fn __new__<'p>(
        py: Python<'p>,
        name: &Bound<'p, PyAny>,
        service: Option<&Bound<'p, PyAny>>,
        resource: Option<&Bound<'p, PyAny>>,
        span_type: Option<&Bound<'p, PyAny>>,
        trace_id: Option<&Bound<'p, PyAny>>,
        span_id: Option<&Bound<'p, PyAny>>,
        parent_id: Option<&Bound<'p, PyAny>>,
        start: Option<&Bound<'p, PyAny>>,
        context: Option<&Bound<'p, PyAny>>, // parent Context, or None for a root span
        on_finish: Option<&Bound<'p, PyAny>>, // placeholder, not used
        span_api: Option<&Bound<'p, PyAny>>,
        // Accept *args/**kwargs so subclasses don't need to override __new__
        args: &Bound<'p, PyTuple>,
        kwargs: Option<&Bound<'p, PyDict>>,
    ) -> PyResult<Self> {
        let mut span = Self {
            name: extract_backed_string_or_default(name),
            ..Self::default()
        };
        match service {
            Some(obj) => span.service = extract_backed_string_or_none(obj),
            // Directly set py_none to avoid creating a bound None and going through extraction
            None => span.service = PyBackedString::py_none(py),
        }
        // Set resource to the provided value, or default to name if None
        // Use clone_ref for efficient refcount increment with Python token
        match resource {
            Some(obj) => span.resource = extract_backed_string_or_default(obj),
            None => span.resource = span.name.clone_ref(py),
        }
        span.span_type = span_type
            .map(|obj| extract_backed_string_or_none(obj))
            .unwrap_or_else(|| PyBackedString::py_none(py));
        // Initialize parent_id: None or invalid → 0 (no parent), Some(int) → parent_id
        span.parent_id = parent_id
            .and_then(|obj| obj.extract::<u64>().ok())
            .unwrap_or(0);
        // Handle start parameter: None means capture current time, otherwise convert seconds to nanoseconds
        span.start = match start {
            None => wall_clock_ns(), // Common case: native time capture
            Some(obj) => {
                // start is in seconds (float or int), convert to nanoseconds
                obj.extract::<f64>()
                    .map(|s| (s * 1e9) as i64)
                    .or_else(|_| obj.extract::<i64>().map(|s| s * 1_000_000_000))
                    .unwrap_or_else(|_| wall_clock_ns()) // Invalid value: fall back to current time
            }
        };
        // duration defaults to None ("not finished") via Default — no init needed.
        // Initialize span_id from parameter or generate random
        span.span_id = span_id
            .and_then(|obj| obj.extract::<u64>().ok())
            .unwrap_or_else(crate::rand::rand64bits);
        // Initialize trace_id: use provided value, or generate based on 128-bit mode config.
        // When auto-generating, reads the Rust-owned AtomicBool set by Python Config.__init__:
        //   enabled  → generate_128bit_trace_id() (SystemTime upper bits + random lower bits)
        //   disabled → rand64bits() cast to u128   (random 64-bit value, upper bits zero)
        // The stored value is always the full intended ID; no masking is applied on reads.
        //
        // Optimization: when the caller passes a Python int, we seed `_trace_id_py` with it
        // directly.  This avoids allocating a brand-new PyLong when `span.trace_id` is first
        // read — the caller's object is already alive and can be reused.
        let trace_id_cached = match trace_id {
            Some(obj) => match obj.extract::<u128>() {
                Ok(id) => {
                    span.set_trace_id_native(id);
                    // Seed the cache with the caller-provided Python int.
                    Some(obj.clone().unbind())
                }
                Err(_) => {
                    // Invalid type — fall through to auto-generation.
                    let id = if crate::config::get_128_bit_trace_id_enabled() {
                        crate::rand::generate_128bit_trace_id()
                    } else {
                        crate::rand::rand64bits() as u128
                    };
                    span.set_trace_id_native(id);
                    None
                }
            },
            None => {
                let id = if crate::config::get_128_bit_trace_id_enabled() {
                    crate::rand::generate_128bit_trace_id()
                } else {
                    crate::rand::rand64bits() as u128
                };
                span.set_trace_id_native(id);
                None
            }
        };
        // Override the None left by set_trace_id_native with the pre-seeded cache (if any).
        span._trace_id_py = trace_id_cached;
        // Initialize span_api: use provided value or default to "datadog"
        span.span_api = span_api
            .map(|obj| extract_backed_string_or_default(obj))
            .unwrap_or_else(|| PyBackedString::from_static_str("datadog"));
        // `context` is the parent Context, or None for a root span.
        span._parent_context = context.and_then(|ctx| ctx.extract().ok());
        if span._parent_context.is_none() {
            // A root span owns fresh, unshared trace-level state. Building its Context
            // here, before the span can be published, keeps concurrent first readers from
            // building divergent state without needing a lock.
            span._context = Some(Context::new_root(py, span.trace_id, span.span_id as u128)?);
        }
        Ok(span)
    }

    #[getter]
    #[inline(always)]
    fn get_name<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        // Use as_py to handle both stored (zero-copy) and static (interned) strings
        with_ref(slf, |s| s.name.as_py(slf.py()))
    }

    #[setter]
    #[inline(always)]
    fn set_name(slf: &Bound<'_, Self>, name: &Bound<'_, PyAny>) -> PyResult<()> {
        let name = extract_backed_string_or_default(name);
        // Replaced strings are dropped after the borrow ends, as in set_attribute.
        with_mut(slf, |s| std::mem::replace(&mut s.name, name)).map(drop)
    }

    #[getter]
    #[inline(always)]
    fn get_service<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = slf.py();
        // Return None for Python None, otherwise return the string (stored or interned)
        with_ref(slf, |s| {
            if s.service.is_py_none(py) {
                None
            } else {
                Some(s.service.as_py(py))
            }
        })
    }

    #[setter]
    #[inline(always)]
    fn set_service(slf: &Bound<'_, Self>, service: &Bound<'_, PyAny>) -> PyResult<()> {
        let service = extract_backed_string_or_none(service);
        with_mut(slf, |s| std::mem::replace(&mut s.service, service)).map(drop)
    }

    #[getter]
    #[inline(always)]
    fn get_resource<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        // Use as_py to handle both stored (zero-copy) and static (interned) strings
        with_ref(slf, |s| s.resource.as_py(slf.py()))
    }

    #[setter]
    #[inline(always)]
    fn set_resource(slf: &Bound<'_, Self>, resource: &Bound<'_, PyAny>) -> PyResult<()> {
        let resource = extract_backed_string_or_default(resource);
        with_mut(slf, |s| std::mem::replace(&mut s.resource, resource)).map(drop)
    }

    #[getter]
    #[inline(always)]
    fn get_span_type<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = slf.py();
        with_ref(slf, |s| {
            if s.span_type.is_py_none(py) {
                None
            } else {
                Some(s.span_type.as_py(py))
            }
        })
    }

    #[setter]
    #[inline(always)]
    fn set_span_type(slf: &Bound<'_, Self>, span_type: &Bound<'_, PyAny>) -> PyResult<()> {
        let span_type = extract_backed_string_or_none(span_type);
        with_mut(slf, |s| std::mem::replace(&mut s.span_type, span_type)).map(drop)
    }

    // start_ns property (maps to self.start)
    #[getter]
    #[inline(always)]
    fn get_start_ns(slf: &Bound<'_, Self>) -> PyResult<i64> {
        with_ref(slf, |s| s.start)
    }

    #[setter]
    #[inline(always)]
    fn set_start_ns(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let start = extract_i64_or_default(value);
        with_mut(slf, |s| s.start = start)
    }

    // duration_ns property (maps to self.duration)
    // Returns None if duration is not set, else returns the value
    #[getter]
    #[inline(always)]
    fn get_duration_ns(slf: &Bound<'_, Self>) -> PyResult<Option<i64>> {
        with_ref(slf, |s| s.duration)
    }

    #[setter]
    #[inline(always)]
    fn set_duration_ns(slf: &Bound<'_, Self>, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let duration = value.and_then(|obj| {
            obj.extract::<i64>()
                .or_else(|_| obj.extract::<f64>().map(|f| f as i64))
                .ok()
        });
        with_mut(slf, |s| s.duration = duration)
    }

    // error property
    #[getter]
    #[inline(always)]
    fn get_error(slf: &Bound<'_, Self>) -> PyResult<i32> {
        with_ref(slf, |s| s.error)
    }

    #[setter]
    #[inline(always)]
    fn set_error(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let error = extract_i32_or_default(value);
        with_mut(slf, |s| s.error = error)
    }

    // span_id property
    #[getter]
    #[inline(always)]
    fn get_span_id(slf: &Bound<'_, Self>) -> PyResult<u64> {
        with_ref(slf, |s| s.span_id)
    }

    #[setter]
    #[inline(always)]
    fn set_span_id(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        // Extract u64, silently ignore invalid types (keep existing value)
        match value.extract::<u64>() {
            Ok(id) => with_mut(slf, |s| s.span_id = id),
            Err(_) => Ok(()),
        }
    }

    // trace_id property - returns the stored trace_id as-is
    #[getter]
    #[inline(always)]
    fn get_trace_id<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        // Lazy-init: create the Python int on first read, reuse on subsequent reads.
        // Invalidated (set to None) on every write to trace_id.
        // trace_id is always the source of truth; _trace_id_py is purely a Python-side cache.
        with_mut(slf, |s| {
            if s._trace_id_py.is_none() {
                let val = s.trace_id;
                // SAFETY: u128 can always be converted to a Python int
                s._trace_id_py = Some(
                    val.into_pyobject(py)
                        .expect("u128 into_pyobject")
                        .into_any()
                        .unbind(),
                );
            }
            // SAFETY: guaranteed Some above
            s._trace_id_py.as_ref().unwrap().bind(py).clone()
        })
    }

    #[setter]
    #[inline(always)]
    fn set_trace_id(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        // Extract u128, silently ignore invalid types (keep existing value)
        match value.extract::<u128>() {
            Ok(id) => with_mut(slf, |s| {
                // Taken out first, so that the cached object is dropped after the borrow.
                let cached = s._trace_id_py.take();
                s.set_trace_id_native(id);
                cached
            })
            .map(drop),
            Err(_) => Ok(()),
        }
    }

    // _trace_id_64bits property - always returns lower 64 bits
    #[getter]
    #[inline(always)]
    #[allow(non_snake_case)]
    fn get__trace_id_64bits(slf: &Bound<'_, Self>) -> PyResult<u64> {
        with_ref(slf, |s| (s.trace_id & 0xFFFF_FFFF_FFFF_FFFF) as u64)
    }

    // finished property (native for performance - avoids Python property hop)
    #[getter]
    #[inline(always)]
    fn get_finished(slf: &Bound<'_, Self>) -> PyResult<bool> {
        with_ref(slf, |s| s.duration.is_some())
    }

    /// Set the duration unless the span is already finished, and return whether this call set it.
    ///
    /// Checking and setting in one borrow lets only one of several threads run the finish callbacks.
    fn _try_finish(slf: &Bound<'_, Self>, finish_ns: &Bound<'_, PyAny>) -> PyResult<bool> {
        let finish_ns = finish_ns
            .extract::<i64>()
            .or_else(|_| finish_ns.extract::<f64>().map(|f| f as i64))?;
        with_mut(slf, |s| {
            if s.duration.is_some() {
                return false;
            }
            // be defensive so we don't die if start isn't set
            s.duration = Some(if s.start == 0 {
                0
            } else {
                finish_ns.saturating_sub(s.start)
            });
            true
        })
    }

    // start property - converts start (nanoseconds) to seconds
    #[getter]
    #[inline(always)]
    fn get_start(slf: &Bound<'_, Self>) -> PyResult<f64> {
        with_ref(slf, |s| s.start as f64 / 1e9)
    }

    #[setter]
    #[inline(always)]
    fn set_start(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        // Convert seconds to nanoseconds
        let start = value
            .extract::<f64>()
            .map(|s| (s * 1e9) as i64)
            .or_else(|_| value.extract::<i64>().map(|s| s * 1_000_000_000))
            .unwrap_or(0);
        with_mut(slf, |s| s.start = start)
    }

    // duration property - converts duration (nanoseconds) to seconds
    // Returns None if duration is not set, else returns seconds as f64
    #[getter]
    #[inline(always)]
    fn get_duration(slf: &Bound<'_, Self>) -> PyResult<Option<f64>> {
        with_ref(slf, |s| s.duration.map(|d| d as f64 / 1e9))
    }

    #[setter]
    #[inline(always)]
    fn set_duration(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        // Convert seconds to nanoseconds
        let duration = value
            .extract::<f64>()
            .map(|s| (s * 1e9) as i64)
            .or_else(|_| value.extract::<i64>().map(|s| s * 1_000_000_000))
            .ok();
        with_mut(slf, |s| s.duration = duration)
    }

    // parent_id property
    // Returns None if parent_id is 0 (no parent), else returns the value
    #[getter]
    #[inline(always)]
    fn get_parent_id(slf: &Bound<'_, Self>) -> PyResult<Option<u64>> {
        with_ref(slf, |s| (s.parent_id != 0).then_some(s.parent_id))
    }

    #[setter]
    #[inline(always)]
    fn set_parent_id(slf: &Bound<'_, Self>, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        // None clears the parent; an invalid value keeps the existing one.
        let parent_id = match value {
            None => 0,
            Some(obj) => match obj.extract::<u64>() {
                Ok(id) => id,
                Err(_) => return Ok(()),
            },
        };
        with_mut(slf, |s| s.parent_id = parent_id)
    }

    // _span_api property
    #[getter(_span_api)]
    #[inline(always)]
    fn get_span_api<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        with_ref(slf, |s| s.span_api.as_py(slf.py()))
    }

    #[setter(_span_api)]
    #[inline(always)]
    fn set_span_api(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let span_api = extract_backed_string_or_default(value);
        with_mut(slf, |s| std::mem::replace(&mut s.span_api, span_api)).map(drop)
    }

    // _parent property — the parent Span, or None for a root span.
    #[getter(_parent)]
    #[inline(always)]
    fn get_parent<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = slf.py();
        with_ref(slf, |s| s._parent.as_ref().map(|p| p.bind(py).clone()))
    }

    #[setter(_parent)]
    #[inline(always)]
    fn set_parent(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        // None → no parent; any other value is stored as-is.
        let value = if value.is_none() {
            None
        } else {
            Some(value.clone().unbind())
        };
        with_mut(slf, |s| std::mem::replace(&mut s._parent, value)).map(drop)
    }

    // _local_root property — the local root Span, or self when this is the root.
    #[getter(_local_root)]
    #[inline(always)]
    fn get_local_root<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, SpanData>> {
        let py = slf.py();
        let root = with_ref(slf, |s| {
            s._local_root.as_ref().map(|span| span.clone_ref(py))
        })?;
        Ok(root
            .map(|span| span.into_bound(py))
            .unwrap_or_else(|| slf.clone()))
    }

    #[setter(_local_root)]
    #[inline(always)]
    fn set_local_root(slf: &Bound<'_, Self>, value: Option<&Bound<'_, SpanData>>) -> PyResult<()> {
        let value = value
            .and_then(|value| (!value.as_any().is(slf.as_any())).then(|| value.clone().unbind()));
        // Releasing the borrow before the replaced reference is dropped avoids
        // a re-entrant finalizer observing an active mutable SpanData borrow.
        with_mut(slf, |this| std::mem::replace(&mut this._local_root, value)).map(drop)
    }

    #[deleter(_local_root)]
    #[inline(always)]
    fn del_local_root(slf: &Bound<'_, Self>) -> PyResult<()> {
        with_mut(slf, |this| std::mem::take(&mut this._local_root)).map(drop)
    }

    // _service_entry_span property — the service entry Span, or self when this is it.
    #[getter(_service_entry_span)]
    #[inline(always)]
    fn get_service_entry_span<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, SpanData>> {
        let py = slf.py();
        let entry = with_ref(slf, |s| {
            s._service_entry_span
                .as_ref()
                .map(|span| span.clone_ref(py))
        })?;
        Ok(entry
            .map(|span| span.into_bound(py))
            .unwrap_or_else(|| slf.clone()))
    }

    #[setter(_service_entry_span)]
    #[inline(always)]
    fn set_service_entry_span(
        slf: &Bound<'_, Self>,
        value: Option<&Bound<'_, SpanData>>,
    ) -> PyResult<()> {
        let value = value
            .and_then(|value| (!value.as_any().is(slf.as_any())).then(|| value.clone().unbind()));
        // See set_local_root: dropping a Python reference can invoke arbitrary
        // Python finalizers, so it must happen after releasing the native borrow.
        with_mut(slf, |this| {
            std::mem::replace(&mut this._service_entry_span, value)
        })
        .map(drop)
    }

    #[deleter(_service_entry_span)]
    #[inline(always)]
    fn del_service_entry_span(slf: &Bound<'_, Self>) -> PyResult<()> {
        with_mut(slf, |this| std::mem::take(&mut this._service_entry_span)).map(drop)
    }

    /// Attach a newly-created child span and derive its local-root and
    /// same-service entry relationships in one native operation.
    fn _inherit_from_parent(slf: &Bound<'_, Self>, parent: &Bound<'_, SpanData>) -> PyResult<()> {
        if parent.is(slf) {
            return Ok(());
        }

        let py = slf.py();
        let parent_ref = parent.clone().unbind().into_any();
        let parent_span_ref = parent.clone().unbind();
        // Read the child, then the parent, one borrow at a time: py_lock does not nest borrows
        // of different objects.
        let child_service = with_ref(slf, |child| child.service.clone_ref(py))?;
        let (inherits_service_entry, local_root, service_entry_span) =
            with_ref(parent, |parent| {
                (
                    parent.service == child_service,
                    parent
                        ._local_root
                        .as_ref()
                        .map(|span| span.clone_ref(py))
                        .unwrap_or_else(|| parent_span_ref.clone_ref(py)),
                    parent
                        ._service_entry_span
                        .as_ref()
                        .map(|span| span.clone_ref(py))
                        .unwrap_or_else(|| parent_span_ref.clone_ref(py)),
                )
            })?;
        let service_entry_span = inherits_service_entry.then_some(service_entry_span);

        let replaced = with_mut(slf, |child| {
            let old_parent = child._parent.replace(parent_ref);
            let old_local_root = child._local_root.replace(local_root);
            let old_service_entry_span =
                std::mem::replace(&mut child._service_entry_span, service_entry_span);
            (old_parent, old_local_root, old_service_entry_span)
        })?;
        drop(replaced);
        Ok(())
    }

    // _parent_context property — the parent Context, or None.
    #[getter(_parent_context)]
    #[inline(always)]
    fn get_parent_context<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<Option<Bound<'py, crate::context::Context>>> {
        let py = slf.py();
        with_ref(slf, |s| {
            s._parent_context.as_ref().map(|c| c.bind(py).clone())
        })
    }

    #[setter(_parent_context)]
    #[inline(always)]
    fn set_parent_context(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let value = if value.is_none() {
            None
        } else {
            // Silently ignore non-Context values, matching other setters' defensive style.
            value.extract::<Py<crate::context::Context>>().ok()
        };
        with_mut(slf, |s| std::mem::replace(&mut s._parent_context, value)).map(drop)
    }

    /// The trace context for this span.
    ///
    /// For a child span this is a copy of the parent context that shares the trace-level
    /// ``_meta``/``_metrics``/``_baggage`` while carrying this span's own
    /// ``trace_id``/``span_id``; for a root span it is fresh trace-level state. Child
    /// contexts are built lazily on first read; root contexts are built eagerly at
    /// construction (before the span is published) so the build cannot race across threads.
    ///
    /// Takes `slf` rather than `&mut self` so no borrow of this span is held while a
    /// `Context` subclass's Python `copy` override runs.
    #[getter(context)]
    pub(crate) fn get_context<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Context>> {
        let py = slf.py();

        let (context, parent, trace_id, span_id) = with_ref(slf, |this| {
            let context = this._context.as_ref().map(|ctx| ctx.clone_ref(py));
            // The parent is only needed to build a missing context.
            let parent = match context {
                Some(_) => None,
                None => this._parent_context.as_ref().map(|p| p.clone_ref(py)),
            };
            (context, parent, this.trace_id, this.span_id as u128)
        })?;
        if let Some(context) = context {
            return Ok(context.into_bound(py));
        }

        let new_ctx = match parent.map(|p| p.into_bound(py)) {
            // Fast path for the base class; a Python subclass may override `copy`, so
            // route through Python dispatch for those.
            Some(parent) if parent.is_exact_instance_of::<Context>() => {
                Context::copy_native(&parent, Some(trace_id), Some(span_id))?.into_bound(py)
            }
            Some(parent) => parent
                .call_method1("copy", (trace_id, span_id))?
                .cast_into()?,
            None => Context::new_root(py, trace_id, span_id)?.into_bound(py),
        };

        // Two threads can build the first context of the same child span at once. The first
        // one stored wins, so every reader of this span shares one trace-level state.
        let new_ref = new_ctx.clone().unbind();
        let existing = with_mut(slf, |this| match &this._context {
            Some(existing) => Some(existing.clone_ref(py)),
            None => {
                this._context = Some(new_ref);
                None
            }
        })?;
        Ok(match existing {
            Some(existing) => existing.into_bound(py),
            None => new_ctx,
        })
    }

    /// Set the decision-maker tag; callers decide whether an existing value can be replaced.
    fn _set_sampling_decision_maker(
        slf: &Bound<'_, Self>,
        sampling_mechanism: i64,
    ) -> PyResult<String> {
        let context = Self::get_context(slf)?;
        let value = format!("-{}", sampling_mechanism);
        let meta = Context::get_meta(&context)?;
        meta.set_item(SAMPLING_DECISION_TRACE_TAG_KEY, &value)?;
        Ok(value)
    }

    /// Set the mechanism before publishing the priority so injection sees the intended reason.
    #[pyo3(signature = (decision, sampling_mechanism=MANUAL_SAMPLING_MECHANISM))]
    fn _override_sampling_decision(
        slf: &Bound<'_, Self>,
        decision: Option<&Bound<'_, PyAny>>,
        sampling_mechanism: i64,
    ) -> PyResult<()> {
        Self::_set_sampling_decision_maker(slf, sampling_mechanism)?;
        // Metadata callbacks can replace the context, so resolve it again before publishing.
        let context = Self::get_context(slf)?;
        if context.is_exact_instance_of::<Context>() {
            Context::_publish_sampling_decision(&context, decision, 0.0, false)?;
        } else {
            context.call_method1("_publish_sampling_decision", (decision, 0.0, false))?;
        }
        for key in SAMPLING_RATE_KEYS {
            let root = Self::get_local_root(slf)?;
            let removed = with_mut(&root, |root| root.attributes.remove_entry(key))?;
            // Attribute keys and values can own Python objects with reentrant finalizers.
            drop(removed);
        }
        Ok(())
    }

    /// Takes `slf` rather than `&mut self` so the native borrow is released before the old
    /// value is dropped: `Context` is `weakref`-enabled, so dropping the last strong
    /// reference can run a weakref callback/finalizer, and one that re-enters this same
    /// `SpanData` would otherwise hit "already mutably borrowed".
    ///
    /// Raises `TypeError` for anything other than a `Context` or `None`: the field is a
    /// native `Option<Py<Context>>`, and discarding an unrecognized value would make a later
    /// `context` read fabricate unrelated trace state.
    #[setter(context)]
    fn set_context(slf: &Bound<'_, Self>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let new_value: Option<Py<Context>> = value
            .extract()
            .map_err(|_| PyTypeError::new_err("context must be a Context instance or None"))?;
        let old = with_mut(slf, |this| std::mem::replace(&mut this._context, new_value))?;
        drop(old);
        Ok(())
    }

    /// Return the context a child span should inherit trace-level state from.
    ///
    /// Reuses a context that already holds this trace's shared `_meta`/`_metrics`/
    /// `_baggage` — this span's own context if it was built, otherwise its (local)
    /// parent-context — so a deep local trace materializes a single Context instead of
    /// one per span. A remote parent-context is never handed down: a local child's
    /// parent-context must stay local so `_is_remote`/reactivation keep their meaning, so
    /// a distributed entry span materializes its (local) context once here.
    fn _context_for_child<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Context>> {
        let py = slf.py();

        let (own, parent) = with_ref(slf, |this| {
            let own = this._context.as_ref().map(|c| c.clone_ref(py));
            // The parent context is only needed when the span has no context of its own.
            let parent = match own {
                Some(_) => None,
                None => this._parent_context.as_ref().map(|p| p.clone_ref(py)),
            };
            (own, parent)
        })?;
        if let Some(ctx) = own {
            return Ok(ctx.into_bound(py));
        }
        if let Some(parent) = parent.map(|p| p.into_bound(py)) {
            if !with_ref(&parent, |parent| parent.is_remote)? {
                return Ok(parent);
            }
        }

        Self::get_context(slf)
    }

    // _is_top_level property (native for performance - avoids Python property hop).
    // A span is top-level if it has no parent, or if its own service is set
    // and differs from its parent's service.
    #[getter(_is_top_level)]
    #[inline(always)]
    fn get_is_top_level(slf: &Bound<'_, Self>) -> PyResult<bool> {
        let py = slf.py();
        let parent_and_service = with_ref(slf, |this| {
            this._parent
                .as_ref()
                .map(|parent| (parent.clone_ref(py), this.service.clone_ref(py)))
        })?;
        let Some((parent, service)) = parent_and_service else {
            return Ok(true);
        };
        if service.is_py_none(py) {
            return Ok(false);
        }
        match parent.bind(py).cast::<SpanData>() {
            Ok(parent_span) => with_ref(parent_span, |parent_span| {
                parent_span.service.is_py_none(py) || parent_span.service != service
            }),
            // Non-native parent object (shouldn't normally happen) - default to top-level.
            Err(_) => Ok(true),
        }
    }

    // ── Attribute API (meta / metrics) ──────────────────────────────────────

    /// Set a tag/metric on the span. Stores the value in the unified `attributes` map,
    /// preserving the original Python type (str → Str, int/bool → Int, float → Float).
    ///
    /// Special case: `http.status_code` is always coerced to a string so the trace agent
    /// can compute HTTP metrics from the meta tag.
    ///
    /// Supported value types: str, int, float. Other types are coerced on a best-effort
    /// basis (bytes → UTF-8 decoded str, oversized ints → str, arbitrary objects → str).
    #[pyo3(name = "_set_attribute")]
    fn set_attribute(
        slf: &Bound<'_, Self>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
    ) -> pyo3::PyResult<()> {
        if let Some((attr_key, attr_value)) = extract_attribute(key, value) {
            let replaced = with_mut(slf, |span| span.attributes.insert(attr_key, attr_value))?;
            // A replaced str subclass can run Python finalization when its last
            // reference is dropped, so release the SpanData borrow first.
            drop(replaced);
        }
        Ok(())
    }

    /// Set multiple attributes from a dict/mapping, routing each value via `_set_attribute`.
    ///
    /// Accepts any Python dict (fast path) or any object that implements the mapping protocol
    /// (e.g. `collections.OrderedDict`, `types.MappingProxyType`). If the argument supports
    /// neither, the call is a no-op. Invalid value types follow the same coercion rules as
    /// `_set_attribute`.
    #[pyo3(name = "_set_attributes")]
    fn set_attributes(slf: &Bound<'_, Self>, attrs: &Bound<'_, PyAny>) -> pyo3::PyResult<()> {
        if let Ok(d) = attrs.cast_exact::<PyDict>() {
            for (k, v) in dict_snapshot(d)?.iter() {
                Self::set_attribute(slf, &k, &v)?;
            }
        } else if let Ok(m) = attrs.cast::<PyMapping>() {
            if let Ok(items) = m.items() {
                for item in items.iter() {
                    let Ok(pair) = item.cast::<PyTuple>() else {
                        continue;
                    };
                    let Ok(k) = pair.get_item(0) else {
                        continue;
                    };
                    let Ok(v) = pair.get_item(1) else {
                        continue;
                    };
                    Self::set_attribute(slf, &k, &v)?;
                }
            }
        }
        // Not a dict or mapping — bail silently.
        Ok(())
    }

    /// Return True if the span has an attribute with the given key.
    #[pyo3(name = "_has_attribute")]
    fn has_attribute(slf: &Bound<'_, Self>, key: &Bound<'_, PyAny>) -> PyResult<bool> {
        let Ok(k) = key.cast::<PyString>() else {
            return Ok(false);
        };
        let Ok(k_str) = k.to_str() else {
            return Ok(false);
        };
        with_ref(slf, |s| s.attributes.contains_key(k_str))
    }

    /// Remove an attribute by key.
    #[pyo3(name = "_remove_attribute")]
    fn remove_attribute(slf: &Bound<'_, Self>, key: &Bound<'_, PyAny>) -> PyResult<()> {
        let Ok(k) = key.cast::<PyString>() else {
            return Ok(());
        };
        let Ok(k_str) = k.to_str() else {
            return Ok(());
        };
        // The removed key and value can own Python objects with finalizers.
        with_mut(slf, |s| s.attributes.remove_entry(k_str)).map(drop)
    }

    /// Return the raw stored value for the given key, or None if not found.
    /// Returns the natural Python type: str for Str, int for Int, float for Float.
    #[pyo3(name = "_get_attribute")]
    fn get_attribute<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = slf.py();
        let Some(k_str) = key.cast::<PyString>().ok().and_then(|k| k.to_str().ok()) else {
            return Ok(None);
        };
        with_ref(slf, |s| s.attributes.get(k_str).map(|v| v.as_py(py)))
    }

    /// Return the string attribute for the given key, or None if not a Str variant.
    #[pyo3(name = "_get_str_attribute")]
    fn get_str_attribute<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = slf.py();
        let Some(k_str) = key.cast::<PyString>().ok().and_then(|k| k.to_str().ok()) else {
            return Ok(None);
        };
        with_ref(slf, |s| match s.attributes.get(k_str)? {
            AttributeValue::Str(s) => Some(s.bind(py).clone().into_any()),
            _ => None,
        })
    }

    /// Return the numeric attribute for the given key, or None if not a numeric variant.
    /// Returns int for Int values and float for Float values, preserving the original type.
    #[pyo3(name = "_get_numeric_attribute")]
    fn get_numeric_attribute<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'_, PyAny>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let py = slf.py();
        let Some(k_str) = key.cast::<PyString>().ok().and_then(|k| k.to_str().ok()) else {
            return Ok(None);
        };
        with_ref(slf, |s| match s.attributes.get(k_str)? {
            AttributeValue::Int(i) => {
                Some(i.into_pyobject(py).expect("i64 into_pyobject").into_any())
            }
            AttributeValue::Float(f) => {
                Some(f.into_pyobject(py).expect("f64 into_pyobject").into_any())
            }
            AttributeValue::Str(_) => None,
        })
    }

    /// Return all attributes merged into a single dict.
    /// Values are the natural Python type (str, int, or float).
    /// Used by callers that propagate span attributes (e.g. parent-span copy).
    #[pyo3(name = "_get_attributes")]
    fn get_attributes<'py>(slf: &Bound<'py, Self>) -> pyo3::PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        with_ref(slf, |s| {
            let d = PyDict::new(py);
            for (k, v) in &s.attributes {
                d.set_item(k.as_bound(py), v.as_py(py))?;
            }
            Ok(d)
        })?
    }

    /// Return all Str-variant attributes as a Python dict snapshot.
    /// Used by the Python encoder to build the v0.4 `meta` dict.
    /// Note: Int values with abs > 2^53 are NOT folded in here; the encoder
    /// is responsible for moving them from metrics to meta at encode time.
    #[pyo3(name = "_get_str_attributes")]
    fn get_str_attributes<'py>(slf: &Bound<'py, Self>) -> pyo3::PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        with_ref(slf, |s| {
            let d = PyDict::new(py);
            for (k, v) in &s.attributes {
                if let AttributeValue::Str(s) = v {
                    d.set_item(k.as_bound(py), s.bind(py))?;
                }
            }
            Ok(d)
        })?
    }

    /// Return all numeric (Int and Float) attributes as a Python dict snapshot.
    /// Int values are returned as Python int; Float values as Python float.
    /// Used by the Python encoder to build the v0.4 `metrics` dict.
    /// Note: the encoder is responsible for moving Int values with abs > 2^53
    /// out of metrics and into meta as strings before serialization.
    #[pyo3(name = "_get_numeric_attributes")]
    fn get_numeric_attributes<'py>(slf: &Bound<'py, Self>) -> pyo3::PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        with_ref(slf, |s| {
            let d = PyDict::new(py);
            for (k, v) in &s.attributes {
                match v {
                    AttributeValue::Int(i) => {
                        d.set_item(k.as_bound(py), *i)?;
                    }
                    AttributeValue::Float(f) => {
                        d.set_item(k.as_bound(py), *f)?;
                    }
                    AttributeValue::Str(_) => {}
                }
            }
            Ok(d)
        })?
    }

    /// Apply setdefault semantics from a Python dict/mapping: for each key/value pair,
    /// if the key is not already present in either meta or metrics, insert it
    /// (routing str→meta, numeric→metrics). Keys that already exist are skipped.
    ///
    /// Accepts any Python dict (fast path) or mapping. Bails silently on bad input.
    /// The source dictionaries are shared trace-level state.
    #[pyo3(name = "_set_default_attributes")]
    fn set_default_attributes(
        slf: &Bound<'_, Self>,
        values: &Bound<'_, PyAny>,
    ) -> pyo3::PyResult<()> {
        if let Ok(d) = values.cast_exact::<PyDict>() {
            for (k, v) in dict_snapshot(d)?.iter() {
                set_default_attribute(slf, &k, &v, None)?;
            }
        } else if let Ok(m) = values.cast::<PyMapping>() {
            if let Ok(items) = m.items() {
                for item in items.iter() {
                    let Ok(pair) = item.cast::<PyTuple>() else {
                        continue;
                    };
                    let Ok(k) = pair.get_item(0) else {
                        continue;
                    };
                    let Ok(v) = pair.get_item(1) else {
                        continue;
                    };
                    set_default_attribute(slf, &k, &v, None)?;
                }
            }
        }
        // Not a dict or mapping — bail silently.
        Ok(())
    }

    /// Copy shared Context state while excluding propagation-only W3C state.
    #[pyo3(name = "_set_default_context_attributes")]
    fn set_default_context_attributes(
        slf: &Bound<'_, Self>,
        meta: &Bound<'_, PyDict>,
        metrics: &Bound<'_, PyDict>,
    ) -> PyResult<()> {
        for (k, v) in dict_snapshot(meta)?.iter() {
            set_default_attribute(slf, &k, &v, Some(&W3C_PROPAGATION_STATE_KEYS))?;
        }
        for (k, v) in dict_snapshot(metrics)?.iter() {
            set_default_attribute(slf, &k, &v, None)?;
        }
        Ok(())
    }
    // meta_struct methods
    //
    // meta_struct maps a key to bytes the product has already encoded, as the agent spec defines
    // it. The `_set_struct_tag` family on the Python `Span` holds live, mutable dicts instead and
    // is transitional: the writers encode those dicts into these methods.

    fn _set_meta_struct(
        slf: &Bound<'_, Self>,
        key: &str,
        value: &Bound<'_, PyBytes>,
    ) -> PyResult<()> {
        let encoded = Bytes::from_owned_bytes(value.as_bytes().to_vec());
        with_mut(slf, |s| {
            match s.meta_struct.iter_mut().find(|(k, _)| k.as_ref() == key) {
                Some((_, slot)) => *slot = encoded,
                None => s
                    .meta_struct
                    .push((PyBackedString::from_owned(key.to_owned()), encoded)),
            }
        })
    }

    fn _get_meta_struct<'py>(
        slf: &Bound<'py, Self>,
        key: &str,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let py = slf.py();
        with_ref(slf, |s| {
            s.meta_struct
                .iter()
                .find(|(k, _)| k.as_ref() == key)
                .map(|(_, v)| PyBytes::new(py, v.as_ref()))
        })
    }

    fn _remove_meta_struct<'py>(
        slf: &Bound<'py, Self>,
        key: &str,
    ) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let removed = with_mut(slf, |s| {
            let index = s.meta_struct.iter().position(|(k, _)| k.as_ref() == key)?;
            // `remove` rather than `swap_remove`: the encoders write the entries in insertion order.
            Some(s.meta_struct.remove(index))
        })?;
        Ok(removed.map(|(_, value)| PyBytes::new(slf.py(), value.as_ref())))
    }

    /// Encode the live struct tags into this span, which the writer calls before it hands the span
    /// to the Rust encoder. A native span holds no live struct tags, so there is nothing to do;
    /// the Python `Span` overrides it.
    fn _encode_struct_tags(_slf: &Bound<'_, Self>) {}

    /// Return the struct tags the Python encoders write. A native span holds only encoded tags; the
    /// Python `Span` overrides it to add the encoding of its live dicts.
    fn _packed_struct_tags<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        Self::_get_meta_structs(slf)
    }

    fn _has_meta_structs(slf: &Bound<'_, Self>) -> PyResult<bool> {
        with_ref(slf, |s| !s.meta_struct.is_empty())
    }

    fn _get_meta_structs<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        let out = PyDict::new(py);
        with_ref(slf, |s| {
            for (k, v) in &s.meta_struct {
                out.set_item(k.as_ref(), PyBytes::new(py, v.as_ref()))?;
            }
            Ok::<_, pyo3::PyErr>(())
        })??;
        Ok(out)
    }
    // --- Span links ---

    /// Add a span link to native storage from raw fields (avoids constructing a PyO3 SpanLink).
    /// Applies dedup logic: span pointers are always appended;
    /// regular links replace any existing link with the same span_id.
    #[pyo3(signature = (trace_id, span_id, tracestate=None, flags=None, attributes=None))]
    fn _set_link(
        slf: &Bound<'_, Self>,
        trace_id: u128,
        span_id: u64,
        tracestate: Option<&Bound<'_, PyAny>>,
        flags: Option<i64>,
        attributes: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let py = slf.py();
        let attrs = match attributes {
            None => Default::default(),
            Some(obj) if obj.is_none() => Default::default(),
            Some(obj) => {
                if let Ok(dict) = obj.cast_exact::<PyDict>() {
                    py_dict_to_link_attrs(py, dict)?
                } else {
                    // Accept any mapping (e.g. OTel BoundedAttributes)
                    let dict = PyDict::new(py);
                    let mapping = obj.cast::<PyMapping>()?;
                    dict.update(mapping)?;
                    py_dict_to_link_attrs(py, &dict)?
                }
            }
        };

        // DEV: is_span_pointer must be computed before build_native_link, which consumes attrs by value.
        let is_span_pointer = attrs
            .get(&PyBackedString::from_static_str("link.kind"))
            .is_some_and(|v| v.as_ref() as &str == "span-pointer");

        // Extract tracestate as PyBackedString; silently default to empty for None or non-string values.
        let tracestate = tracestate
            .and_then(|obj| obj.extract::<PyBackedString>().ok())
            .filter(|s| !s.is_empty())
            .unwrap_or_default();

        let native_link = build_native_link(trace_id, span_id, tracestate, flags, attrs);

        let replaced = with_mut(slf, |s| {
            if is_span_pointer {
                s.span_links.push(native_link);
                return None;
            }
            match s.span_links.iter().position(|l| l.span_id == span_id) {
                Some(idx) => Some(std::mem::replace(&mut s.span_links[idx], native_link)),
                None => {
                    s.span_links.push(native_link);
                    None
                }
            }
        })?;
        // The replaced link owns Python strings; drop them after the borrow ends.
        drop(replaced);
        Ok(())
    }

    /// Add a SpanEvent to native storage.
    #[pyo3(signature = (name, attributes = None, time_unix_nano = None))]
    fn _add_event(
        slf: &Bound<'_, Self>,
        name: &Bound<'_, PyAny>,
        attributes: Option<&Bound<'_, PyAny>>,
        time_unix_nano: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let py = slf.py();
        let name = extract_backed_string_or_default(name);
        let time_unix_nano = extract_time_unix_nano(time_unix_nano);
        let attrs = match attributes {
            None => Default::default(),
            Some(obj) if obj.is_none() => Default::default(),
            Some(obj) => {
                if let Ok(dict) = obj.cast_exact::<PyDict>() {
                    py_dict_to_event_attrs(py, dict)?
                } else {
                    // Accept any mapping
                    let dict = PyDict::new(py);
                    let mapping = obj.cast::<PyMapping>()?;
                    dict.update(mapping)?;
                    py_dict_to_event_attrs(py, &dict)?
                }
            }
        };
        let event = NativeSpanEvent {
            name,
            time_unix_nano,
            attributes: attrs,
        };
        with_mut(slf, |s| s.span_events.push(event))
    }

    /// Materialize all stored links back to PyO3 SpanLink objects.
    fn _get_links(slf: &Bound<'_, Self>) -> PyResult<Vec<Py<SpanLink>>> {
        let py = slf.py();
        with_ref(slf, |s| {
            s.span_links
                .iter()
                .map(|l| native_span_link_to_py(py, l))
                .collect()
        })?
    }

    /// Materialize all stored events back to PyO3 SpanEvent objects.
    fn _get_events(slf: &Bound<'_, Self>) -> PyResult<Vec<Py<SpanEvent>>> {
        let py = slf.py();
        with_ref(slf, |s| {
            s.span_events
                .iter()
                .map(|e| native_span_event_to_py(py, e))
                .collect()
        })?
    }

    fn _has_links(slf: &Bound<'_, Self>) -> PyResult<bool> {
        with_ref(slf, |s| !s.span_links.is_empty())
    }

    fn _has_events(slf: &Bound<'_, Self>) -> PyResult<bool> {
        with_ref(slf, |s| !s.span_events.is_empty())
    }

    // --- Cyclic GC support ---
    //
    // Without these, any reference cycle that passes through `_trace_id_py`
    // (`Py<PyAny>`) or the parent/context links is invisible to CPython's
    // cyclic GC and leaks forever. This was the root cause of a memory
    // regression in 4.x where pure-Python span attributes were migrated to
    // native storage (libdatadog `Span<PyTraceData>`) without preserving the
    // implicit GC traversal that `__slots__` on the Python `Span` class used
    // to provide. The live meta_struct dicts sit in a `Span` slot, which CPython
    // traverses itself.
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        if let Some(o) = &self._trace_id_py {
            visit.call(o)?;
        }
        // Span relationships close span -> ancestor cycles; `_parent_context`
        // can reach back to the span through the Context. All must be visited
        // so the cyclic GC can collect a finished trace.
        if let Some(p) = &self._parent {
            visit.call(p)?;
        }
        if let Some(span) = &self._local_root {
            visit.call(span)?;
        }
        if let Some(span) = &self._service_entry_span {
            visit.call(span)?;
        }
        if let Some(c) = &self._parent_context {
            visit.call(c)?;
        }
        if let Some(c) = &self._context {
            visit.call(c)?;
        }
        // PyBackedString fields hold `Py<PyAny>` storage for str/bytes/None.
        // Atomic types can't form cycles, but visit them for correct refcount
        // accounting.
        self.span_api.traverse(&visit)?;
        self.service.traverse(&visit)?;
        self.name.traverse(&visit)?;
        self.resource.traverse(&visit)?;
        self.span_type.traverse(&visit)?;
        // `self.attributes` is the unified tag/metric store.
        // Keys hold `Py<PyString>`; Str values hold `Py<PyString>`. Int/Float
        // variants are primitive Rust types with no Python references.
        for (k, v) in self.attributes.iter() {
            k.traverse(&visit)?;
            v.traverse(&visit)?;
        }
        // meta_struct values are encoded bytes with no Python references. The keys visit nothing
        // today either, because `_set_meta_struct` copies them into Rust strings. They are
        // visited anyway, like every other `PyBackedString`, so that the GC stays correct if the
        // setter ever keeps the caller's `str` instead of copying it.
        for (k, _) in self.meta_struct.iter() {
            k.traverse(&visit)?;
        }
        for link in self.span_links.iter() {
            link.tracestate.traverse(&visit)?;
            for (k, v) in link.attributes.iter() {
                k.traverse(&visit)?;
                v.traverse(&visit)?;
            }
        }
        for event in self.span_events.iter() {
            event.name.traverse(&visit)?;
            for (k, v) in event.attributes.iter() {
                k.traverse(&visit)?;
                // AttributeAnyValue can wrap an `AttributeArrayValue::String`
                // (or an Array of them) whose `PyBackedString` storage holds a
                // `Py<PyAny>` — typically a `PyString`, but possibly a `str`
                // subclass with a `__dict__` that closes a cycle back to the
                // span. Recurse so the GC sees the SpanData -> attribute-value
                // edge.
                traverse_attr_any(v, &visit)?;
            }
        }
        Ok(())
    }

    fn __clear__(slf: &Bound<'_, Self>) -> PyResult<()> {
        // Reset to Default to drop every owned Python reference so CPython can break
        // cycles. Assigning the whole struct is correct-by-construction: it cannot drift
        // out of sync with __traverse__ when fields are added. `Default` is a valid state
        // (duration -> None = "not finished"); the object is garbage being collected, so
        // resetting scalars and freeing collection buffers here is harmless.
        with_mut(slf, std::mem::take).map(drop)
    }
}

// --- Cyclic GC helpers ---

/// Traverse the Python references reachable through an
/// `AttributeAnyValue<PyTraceData>` (used by span-event attribute values).
fn traverse_attr_any(
    val: &AttributeAnyValue<PyTraceData>,
    visit: &pyo3::PyVisit<'_>,
) -> Result<(), pyo3::PyTraverseError> {
    match val {
        AttributeAnyValue::SingleValue(v) => traverse_attr_array(v, visit),
        AttributeAnyValue::Array(items) => {
            for item in items {
                traverse_attr_array(item, visit)?;
            }
            Ok(())
        }
    }
}

/// Traverse the Python references reachable through an
/// `AttributeArrayValue<PyTraceData>`. Only the `String` variant carries a
/// `PyBackedString`; the rest are primitive Rust types.
fn traverse_attr_array(
    val: &AttributeArrayValue<PyTraceData>,
    visit: &pyo3::PyVisit<'_>,
) -> Result<(), pyo3::PyTraverseError> {
    if let AttributeArrayValue::String(s) = val {
        s.traverse(visit)?;
    }
    Ok(())
}

// --- Conversion helpers ---

/// Build a native SpanLink from raw fields and a pre-computed attributes HashMap.
/// `tracestate` should already be extracted as a PyBackedString (empty for absent).
fn build_native_link(
    trace_id: u128,
    span_id: u64,
    tracestate: PyBackedString,
    flags: Option<i64>,
    attrs: std::collections::HashMap<PyBackedString, PyBackedString>,
) -> NativeSpanLink<PyTraceData> {
    let trace_id_low = trace_id as u64;
    let trace_id_high = (trace_id >> 64) as u64;
    let flags = match flags {
        None => 0u32,
        Some(f) => (f as u32) | SPAN_LINK_FLAGS_PRESENT,
    };
    NativeSpanLink {
        trace_id: trace_id_low,
        trace_id_high,
        span_id,
        attributes: attrs,
        tracestate,
        flags,
    }
}

/// Convert attributes from a PyDict to a HashMap<PyBackedString, PyBackedString> for SpanLink storage.
/// Flattens nested sequences and stringifies all values (mirrors SpanLink::to_dict() logic).
fn py_dict_to_link_attrs(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
) -> PyResult<std::collections::HashMap<PyBackedString, PyBackedString>> {
    let mut out = std::collections::HashMap::new();
    for (k, v) in dict_snapshot(dict)?.iter() {
        for (fk, fv) in flatten_key_value_vec_fn(py, &k, &v)? {
            // fk is a Bound<PyAny> (Python string) — extract as PyBackedString (zero-copy borrow)
            let key: PyBackedString = fk.extract()?;
            // Stringify value: bools as lowercase, others via Python str().
            let py_val_str = if fv.is_instance_of::<PyBool>() {
                let b: bool = fv.extract()?;
                if b { "true" } else { "false" }
                    .into_pyobject(py)?
                    .into_any()
            } else {
                fv.str()?.into_any()
            };
            let val: PyBackedString = py_val_str.extract()?;
            out.insert(key, val);
        }
    }
    Ok(out)
}

/// Convert a PyDict to a HashMap<PyBackedString, AttributeAnyValue<PyTraceData>> for SpanEvent storage.
fn py_dict_to_event_attrs(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
) -> PyResult<std::collections::HashMap<PyBackedString, AttributeAnyValue<PyTraceData>>> {
    let mut out = std::collections::HashMap::new();
    for (k, v) in dict_snapshot(dict)?.iter() {
        let key: PyBackedString = k.extract()?;
        let val = py_value_to_attribute_any_value(py, &v)?;
        out.insert(key, val);
    }
    Ok(out)
}

/// Convert a Python value to AttributeAnyValue<PyTraceData>.
fn py_value_to_attribute_any_value(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<AttributeAnyValue<PyTraceData>> {
    // Must check bool before int (bool is a subclass of int in Python)
    if obj.is_instance_of::<PyBool>() {
        let b: bool = obj.extract()?;
        return Ok(AttributeAnyValue::SingleValue(
            AttributeArrayValue::Boolean(b),
        ));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(AttributeAnyValue::SingleValue(
            AttributeArrayValue::Integer(i),
        ));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(AttributeAnyValue::SingleValue(AttributeArrayValue::Double(
            f,
        )));
    }
    if obj.is_instance_of::<PyList>() {
        let list = obj.cast::<PyList>()?;
        let mut items = Vec::with_capacity(list.len());
        for item in list.iter() {
            items.push(py_value_to_array_value(py, &item)?);
        }
        return Ok(AttributeAnyValue::Array(items));
    }
    // Default: stringify as string
    let s: PyBackedString = obj
        .extract::<PyBackedString>()
        .or_else(|_| obj.str()?.extract::<PyBackedString>())?;
    Ok(AttributeAnyValue::SingleValue(AttributeArrayValue::String(
        s,
    )))
}

/// Convert a Python value to AttributeArrayValue<PyTraceData> (for array elements).
fn py_value_to_array_value(
    _py: Python<'_>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<AttributeArrayValue<PyTraceData>> {
    if obj.is_instance_of::<PyBool>() {
        let b: bool = obj.extract()?;
        return Ok(AttributeArrayValue::Boolean(b));
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(AttributeArrayValue::Integer(i));
    }
    if let Ok(f) = obj.extract::<f64>() {
        return Ok(AttributeArrayValue::Double(f));
    }
    let s: PyBackedString = obj
        .extract()
        .or_else(|_| obj.str()?.extract::<PyBackedString>())?;
    Ok(AttributeArrayValue::String(s))
}

/// Materialize a native SpanLink<PyTraceData> back to a PyO3 SpanLink.
fn native_span_link_to_py(
    py: Python<'_>,
    link: &NativeSpanLink<PyTraceData>,
) -> PyResult<Py<SpanLink>> {
    let trace_id = (link.trace_id as u128) | ((link.trace_id_high as u128) << 64);
    let tracestate = if link.tracestate.is_empty() {
        None
    } else {
        Some(link.tracestate.clone_ref(py))
    };
    let flags = if link.flags & SPAN_LINK_FLAGS_PRESENT != 0 {
        Some((link.flags & !SPAN_LINK_FLAGS_PRESENT) as i64)
    } else {
        None
    };
    // Reconstruct attributes dict from flat string->string map.
    // &PyBackedString implements IntoPyObject — for Python-backed strings this is a zero-copy
    // incref of the original Python object; for static strings it creates an interned PyString.
    let attrs = PyDict::new(py);
    for (k, v) in link.attributes.iter() {
        attrs.set_item(k, v)?;
    }
    Py::new(
        py,
        SpanLink {
            trace_id,
            span_id: link.span_id,
            tracestate,
            flags,
            attributes: attrs.unbind(),
        },
    )
}

/// Materialize a native SpanEvent<PyTraceData> back to a PyO3 SpanEvent.
fn native_span_event_to_py(
    py: Python<'_>,
    event: &NativeSpanEvent<PyTraceData>,
) -> PyResult<Py<SpanEvent>> {
    let attrs = PyDict::new(py);
    for (k, v) in &event.attributes {
        let py_val = attribute_any_value_to_py(py, v)?;
        attrs.set_item(k, py_val)?;
    }
    Py::new(
        py,
        SpanEvent {
            name: event.name.clone_ref(py),
            time_unix_nano: event.time_unix_nano,
            attributes: attrs.unbind(),
        },
    )
}

/// Convert an AttributeAnyValue<PyTraceData> back to a Python object.
fn attribute_any_value_to_py(
    py: Python<'_>,
    val: &AttributeAnyValue<PyTraceData>,
) -> PyResult<Py<PyAny>> {
    match val {
        AttributeAnyValue::SingleValue(v) => array_value_to_py(py, v),
        AttributeAnyValue::Array(items) => {
            let list = PyList::empty(py);
            for item in items {
                list.append(array_value_to_py(py, item)?)?;
            }
            Ok(list.into_any().unbind())
        }
    }
}

/// Convert an AttributeArrayValue<PyTraceData> back to a Python object.
fn array_value_to_py(
    py: Python<'_>,
    val: &AttributeArrayValue<PyTraceData>,
) -> PyResult<Py<PyAny>> {
    match val {
        AttributeArrayValue::String(s) => Ok(s.as_py(py).unbind()),
        AttributeArrayValue::Boolean(b) => Ok(PyBool::new(py, *b).to_owned().into_any().unbind()),
        AttributeArrayValue::Integer(i) => Ok(i.into_pyobject(py)?.into_any().unbind()),
        AttributeArrayValue::Double(f) => Ok(f.into_pyobject(py)?.into_any().unbind()),
    }
}
