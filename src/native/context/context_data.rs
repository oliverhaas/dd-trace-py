use std::sync::OnceLock;

use base64::{engine::general_purpose::STANDARD as BASE64, Engine as _};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    types::{PyAny, PyAnyMethods as _, PyDict, PyDictMethods as _, PyList, PyTuple},
    Bound, IntoPyObject, Py, PyResult, Python,
};

use crate::py_lock::{del_item_ignoring_missing, with_mut, with_ref};

const ORIGIN_KEY: &str = "_dd.origin";
const SAMPLING_PRIORITY_KEY: &str = "_sampling_priority_v1";
const USER_ID_KEY: &str = "_dd.p.usr.id";
const W3C_TRACEPARENT_KEY: &str = "traceparent";
const W3C_TRACESTATE_KEY: &str = "tracestate";
const MAX_UINT_64BITS: u128 = (1u128 << 64) - 1;

type ContextState<'py> = (
    Option<u128>,
    Option<u128>,
    Bound<'py, PyDict>,
    Bound<'py, PyDict>,
    Bound<'py, PyList>,
    Bound<'py, PyDict>,
    bool,
    bool,
    Option<f64>,
);

/// Python helpers used to build and normalize tracestate. Python owns them (and the
/// tracestate size limit) and hands them over through `Context._register_tracestate_helpers`,
/// so this crate never imports ddtrace modules itself.
struct TracestateHelpers {
    w3c_get_dd_list_member: Py<PyAny>,
    w3c_build_tracestate_members: Py<PyAny>,
    normalize_otel_tracestate: Py<PyAny>,
    materialize_otel_sampling_decision: Py<PyAny>,
    tracestate_max_bytes: usize,
}

static TRACESTATE_HELPERS: OnceLock<TracestateHelpers> = OnceLock::new();

fn tracestate_helpers() -> PyResult<&'static TracestateHelpers> {
    TRACESTATE_HELPERS.get().ok_or_else(|| {
        PyRuntimeError::new_err(
            "tracestate helpers are not registered: \
             Context._register_tracestate_helpers() must be called before building a tracestate",
        )
    })
}

#[inline]
fn is_printable_ascii(s: &str) -> bool {
    s.chars().all(|c| (0x20..=0x7E).contains(&(c as u32)))
}

#[inline]
fn del_item_if_present(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<()> {
    if dict.contains(key)? {
        del_item_ignoring_missing(dict, key)?;
    }
    Ok(())
}

#[inline]
fn extract_trace_id(v: Option<&Bound<'_, PyAny>>) -> Option<u128> {
    v.and_then(|v| v.extract::<u128>().ok())
}

#[inline]
fn extract_span_id(v: Option<&Bound<'_, PyAny>>) -> Option<u128> {
    let v = v?;
    if let Ok(id) = v.extract::<u128>() {
        return Some(id);
    }
    v.extract::<&str>()
        .ok()
        .and_then(|s| s.parse::<u128>().ok())
}

#[pyo3::pyclass(name = "Context", module = "ddtrace._trace.context", weakref, subclass)]
pub struct Context {
    pub trace_id: Option<u128>,
    pub span_id: Option<u128>,
    meta: Py<PyDict>,
    metrics: Py<PyDict>,
    baggage: Option<Py<PyDict>>,
    span_links: Option<Py<PyList>>,
    // The Python accessors of the next four fields are pymethods and not `#[pyo3(get, set)]`,
    // so that they borrow through `py_lock` like every other method.
    pub is_remote: bool,
    pub reactivate: bool,
    // Child contexts point the otel_sampling_state_owner at the trace's
    // owning Context. This keeps pending propagation state visible across copies
    // without allocating a holder or storing control data in meta/metrics.
    pub otel_sampling_state_data: Option<f64>,
    pub otel_sampling_state_owner: Option<Py<Context>>,
}

impl Default for Context {
    fn default() -> Self {
        Python::attach(|py| Context {
            trace_id: None,
            span_id: None,
            meta: PyDict::new(py).unbind(),
            metrics: PyDict::new(py).unbind(),
            baggage: None,
            span_links: None,
            is_remote: false,
            reactivate: false,
            otel_sampling_state_data: None,
            otel_sampling_state_owner: None,
        })
    }
}

impl Context {
    fn sampling_priority_f64(slf: &Bound<'_, Self>) -> PyResult<Option<f64>> {
        match Self::get_metrics(slf)?.get_item(SAMPLING_PRIORITY_KEY)? {
            Some(v) => Ok(Some(v.extract::<f64>()?)),
            None => Ok(None),
        }
    }

    fn trace_flags(slf: &Bound<'_, Self>) -> PyResult<u8> {
        let meta = Self::get_meta(slf)?;
        let inherited_flags = meta
            .get_item(W3C_TRACEPARENT_KEY)?
            .and_then(|value| value.extract::<String>().ok())
            .and_then(|value| {
                value
                    .get(53..55)
                    .and_then(|flags| u8::from_str_radix(flags, 16).ok())
            })
            .unwrap_or(0)
            & 0x2;
        let sampled = Self::sampling_priority_f64(slf)?
            .map(|priority| priority > 0.0)
            .unwrap_or(false) as u8;
        Ok(inherited_flags | sampled)
    }

    fn effective_otel_sampling_state(slf: &Bound<'_, Self>) -> PyResult<Option<f64>> {
        let py = slf.py();
        let (owner, own_state) = with_ref(slf, |this| {
            (
                this.otel_sampling_state_owner
                    .as_ref()
                    .map(|owner| owner.clone_ref(py)),
                this.otel_sampling_state_data,
            )
        })?;
        match owner {
            Some(owner) => with_ref(owner.bind(py), |owner| owner.otel_sampling_state_data),
            None => Ok(own_state),
        }
    }

    /// Run `f` on the ot= sampling state, which the owner context stores for its copies.
    fn with_otel_sampling_state<R>(
        slf: &Bound<'_, Self>,
        f: impl FnOnce(&mut Option<f64>) -> R,
    ) -> PyResult<R> {
        let py = slf.py();
        let owner = with_ref(slf, |this| {
            this.otel_sampling_state_owner
                .as_ref()
                .map(|owner| owner.clone_ref(py))
        })?;
        let f = |this: &mut Self| f(&mut this.otel_sampling_state_data);
        match owner {
            Some(owner) => with_mut(owner.bind(py), f),
            None => with_mut(slf, f),
        }
    }

    fn materialize_otel_sampling_decision(slf: &Bound<'_, Self>) -> PyResult<()> {
        // Fast path: a context without a pending state needs no exclusive borrow.
        if Self::effective_otel_sampling_state(slf)?.is_none() {
            return Ok(());
        }

        let py = slf.py();
        // _publish_sampling_decision stores the state and the priority under the same borrow,
        // so reading both here never sees half of a decision.
        let metrics = Self::get_metrics(slf)?;
        let (state, priority) = Self::with_otel_sampling_state(slf, |state| {
            (*state, metrics.get_item(SAMPLING_PRIORITY_KEY))
        })?;
        let Some(sample_rate) = state else {
            return Ok(());
        };
        let sampled = match priority? {
            Some(priority) => priority.extract::<f64>()? > 0.0,
            None => false,
        };
        let (trace_id, meta) = with_ref(slf, |this| (this.trace_id, this.meta.bind(py).clone()))?;
        let probabilistic_decision = sample_rate >= 0.0;
        tracestate_helpers()?
            .materialize_otel_sampling_decision
            .bind(py)
            .call1((
                meta,
                trace_id,
                sampled,
                if probabilistic_decision {
                    sample_rate
                } else {
                    0.0
                },
                probabilistic_decision,
            ))?;
        // Keep a state that another thread stored while the decision was written to meta.
        Self::with_otel_sampling_state(slf, |state| {
            if *state == Some(sample_rate) {
                *state = None;
            }
        })
    }

    fn build_tracestate(slf: &Bound<'_, Self>, parent_id: Option<u128>) -> PyResult<Vec<String>> {
        Self::materialize_otel_sampling_decision(slf)?;
        let py = slf.py();
        let mut dd_list_member: String = tracestate_helpers()?
            .w3c_get_dd_list_member
            .bind(py)
            .call1((slf,))?
            .extract()?;
        if let Some(parent_id) = parent_id {
            let parent_member = format!("p:{:016x}", parent_id);
            dd_list_member = if dd_list_member.is_empty() {
                parent_member
            } else {
                format!("{};{}", parent_member, dd_list_member)
            };
        }

        let raw_tracestate = Self::get_meta(slf)?
            .get_item(W3C_TRACESTATE_KEY)?
            .map(|value| value.extract::<String>())
            .transpose()?
            .unwrap_or_default();
        if raw_tracestate.is_empty() {
            return Ok(if dd_list_member.is_empty() {
                Vec::new()
            } else {
                vec![format!("dd={}", dd_list_member)]
            });
        }
        if raw_tracestate.starts_with("ot=")
            && !raw_tracestate.contains(',')
            && raw_tracestate.is_ascii()
        {
            if dd_list_member.is_empty() {
                return Ok(vec![raw_tracestate]);
            }
            let dd_member = format!("dd={}", dd_list_member);
            if dd_member.len() + raw_tracestate.len() < tracestate_helpers()?.tracestate_max_bytes {
                return Ok(vec![dd_member, raw_tracestate]);
            }
            return Ok(vec![dd_member]);
        }
        tracestate_helpers()?
            .w3c_build_tracestate_members
            .bind(py)
            .call1((raw_tracestate, dd_list_member))?
            .extract()
    }

    /// Native-typed sibling of the `copy` pymethod, used by `SpanData::get_context` to
    /// build a child context without a Python round-trip for `trace_id`/`span_id`.
    pub(crate) fn copy_native<'py>(
        slf: &Bound<'py, Self>,
        trace_id: Option<u128>,
        span_id: Option<u128>,
    ) -> PyResult<Py<Self>> {
        let py = slf.py();

        let (meta, metrics, baggage, otel_sampling_state_owner) = with_mut(slf, |this| {
            (
                this.meta.clone_ref(py),
                this.metrics.clone_ref(py),
                this.baggage
                    .get_or_insert_with(|| PyDict::new(py).unbind())
                    .clone_ref(py),
                this.otel_sampling_state_owner
                    .as_ref()
                    .map(|owner| owner.clone_ref(py)),
            )
        })?;
        let otel_sampling_state_owner =
            Some(otel_sampling_state_owner.unwrap_or_else(|| slf.clone().unbind()));
        let span_links = Some(PyList::empty(py).unbind());

        Py::new(
            py,
            Self {
                trace_id,
                span_id,
                meta,
                metrics,
                baggage: Some(baggage),
                span_links,
                is_remote: false,
                reactivate: false,
                otel_sampling_state_data: None,
                otel_sampling_state_owner,
            },
        )
    }

    /// Fresh trace-level state for a root span's `Context`, built natively (no Python
    /// round-trip) so `SpanData::get_context` can construct it directly.
    pub(crate) fn new_root(py: Python<'_>, trace_id: u128, span_id: u128) -> PyResult<Py<Self>> {
        Py::new(
            py,
            Self {
                trace_id: Some(trace_id),
                span_id: Some(span_id),
                meta: PyDict::new(py).unbind(),
                metrics: PyDict::new(py).unbind(),
                baggage: Some(PyDict::new(py).unbind()),
                span_links: Some(PyList::empty(py).unbind()),
                is_remote: false,
                reactivate: false,
                otel_sampling_state_data: None,
                otel_sampling_state_owner: None,
            },
        )
    }
}

#[pyo3::pymethods]
impl Context {
    #[new]
    #[classmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        trace_id=None,
        span_id=None,
        dd_origin=None,
        sampling_priority=None,
        meta=None,
        metrics=None,
        span_links=None,
        baggage=None,
        is_remote=true,
    ))]
    pub fn __new__<'p>(
        _: &Bound<'p, pyo3::types::PyType>,
        py: Python<'p>,
        trace_id: Option<&Bound<'p, PyAny>>,
        span_id: Option<&Bound<'p, PyAny>>,
        dd_origin: Option<&Bound<'p, PyAny>>,
        sampling_priority: Option<&Bound<'p, PyAny>>,
        meta: Option<&Bound<'p, PyDict>>,
        metrics: Option<&Bound<'p, PyDict>>,
        span_links: Option<&Bound<'p, PyList>>,
        baggage: Option<&Bound<'p, PyDict>>,
        is_remote: bool,
    ) -> PyResult<Self> {
        let meta_dict = meta
            .map(|d| d.clone().unbind())
            .unwrap_or_else(|| PyDict::new(py).unbind());
        if let Some(origin) = dd_origin {
            if let Ok(s) = origin.extract::<&str>() {
                if is_printable_ascii(s) {
                    meta_dict.bind(py).set_item(ORIGIN_KEY, s)?;
                }
            }
        }
        let metrics_dict = metrics
            .map(|d| d.clone().unbind())
            .unwrap_or_else(|| PyDict::new(py).unbind());
        if let Some(sp) = sampling_priority {
            metrics_dict.bind(py).set_item(SAMPLING_PRIORITY_KEY, sp)?;
        }
        if meta_dict.bind(py).contains(W3C_TRACESTATE_KEY)? {
            tracestate_helpers()?
                .normalize_otel_tracestate
                .bind(py)
                .call1((meta_dict.bind(py),))?;
        }
        Ok(Self {
            trace_id: extract_trace_id(trace_id),
            span_id: extract_span_id(span_id),
            meta: meta_dict,
            metrics: metrics_dict,
            baggage: Some(
                baggage
                    .map(|d| d.clone().unbind())
                    .unwrap_or_else(|| PyDict::new(py).unbind()),
            ),
            span_links: Some(
                span_links
                    .map(|l| l.clone().unbind())
                    .unwrap_or_else(|| PyList::empty(py).unbind()),
            ),
            is_remote,
            reactivate: false,
            otel_sampling_state_data: None,
            otel_sampling_state_owner: None,
        })
    }

    #[getter]
    #[inline(always)]
    fn get_trace_id(slf: &Bound<'_, Self>) -> PyResult<Option<u128>> {
        with_ref(slf, |this| this.trace_id)
    }

    #[setter]
    #[inline(always)]
    fn set_trace_id(slf: &Bound<'_, Self>, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let trace_id = match value {
            None => None,
            // An invalid value leaves the current id in place.
            Some(_) => match extract_trace_id(value) {
                Some(id) => Some(id),
                None => return Ok(()),
            },
        };
        with_mut(slf, |this| this.trace_id = trace_id)
    }

    #[getter]
    #[inline(always)]
    fn get_span_id(slf: &Bound<'_, Self>) -> PyResult<Option<u128>> {
        with_ref(slf, |this| this.span_id)
    }

    #[setter]
    #[inline(always)]
    fn set_span_id(slf: &Bound<'_, Self>, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let span_id = match value {
            None => None,
            // An invalid value leaves the current id in place.
            Some(_) => match extract_span_id(value) {
                Some(id) => Some(id),
                None => return Ok(()),
            },
        };
        with_mut(slf, |this| this.span_id = span_id)
    }

    #[getter(_meta)]
    #[inline(always)]
    pub(crate) fn get_meta<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        with_ref(slf, |this| this.meta.bind(slf.py()).clone())
    }

    #[setter(_meta)]
    #[inline(always)]
    fn set_meta(slf: &Bound<'_, Self>, value: &Bound<'_, PyDict>) -> PyResult<()> {
        let value = value.clone().unbind();
        // Drop the replaced dict after the borrow ends: it can run finalizers.
        with_mut(slf, |this| std::mem::replace(&mut this.meta, value)).map(drop)
    }

    #[getter(_metrics)]
    #[inline(always)]
    fn get_metrics<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        with_ref(slf, |this| this.metrics.bind(slf.py()).clone())
    }

    #[setter(_metrics)]
    #[inline(always)]
    fn set_metrics(slf: &Bound<'_, Self>, value: &Bound<'_, PyDict>) -> PyResult<()> {
        let value = value.clone().unbind();
        with_mut(slf, |this| std::mem::replace(&mut this.metrics, value)).map(drop)
    }

    #[getter(_baggage)]
    #[inline(always)]
    fn get_baggage<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        let py = slf.py();
        with_mut(slf, |this| {
            this.baggage
                .get_or_insert_with(|| PyDict::new(py).unbind())
                .bind(py)
                .clone()
        })
    }

    #[setter(_baggage)]
    #[inline(always)]
    fn set_baggage(slf: &Bound<'_, Self>, value: &Bound<'_, PyDict>) -> PyResult<()> {
        let value = Some(value.clone().unbind());
        with_mut(slf, |this| std::mem::replace(&mut this.baggage, value)).map(drop)
    }

    #[getter(_span_links)]
    #[inline(always)]
    fn get_span_links<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        let py = slf.py();
        with_mut(slf, |this| {
            this.span_links
                .get_or_insert_with(|| PyList::empty(py).unbind())
                .bind(py)
                .clone()
        })
    }

    #[setter(_span_links)]
    #[inline(always)]
    fn set_span_links(slf: &Bound<'_, Self>, value: &Bound<'_, PyList>) -> PyResult<()> {
        let value = Some(value.clone().unbind());
        with_mut(slf, |this| std::mem::replace(&mut this.span_links, value)).map(drop)
    }

    #[getter(_is_remote)]
    fn get_is_remote(slf: &Bound<'_, Self>) -> PyResult<bool> {
        with_ref(slf, |this| this.is_remote)
    }

    #[setter(_is_remote)]
    fn set_is_remote(slf: &Bound<'_, Self>, value: bool) -> PyResult<()> {
        with_mut(slf, |this| this.is_remote = value)
    }

    #[getter(_reactivate)]
    fn get_reactivate(slf: &Bound<'_, Self>) -> PyResult<bool> {
        with_ref(slf, |this| this.reactivate)
    }

    #[setter(_reactivate)]
    fn set_reactivate(slf: &Bound<'_, Self>, value: bool) -> PyResult<()> {
        with_mut(slf, |this| this.reactivate = value)
    }

    #[getter(_otel_sampling_state_data)]
    fn get_otel_sampling_state_data(slf: &Bound<'_, Self>) -> PyResult<Option<f64>> {
        with_ref(slf, |this| this.otel_sampling_state_data)
    }

    #[setter(_otel_sampling_state_data)]
    fn set_otel_sampling_state_data(slf: &Bound<'_, Self>, value: Option<f64>) -> PyResult<()> {
        with_mut(slf, |this| this.otel_sampling_state_data = value)
    }

    #[getter(_otel_sampling_state_owner)]
    fn get_otel_sampling_state_owner(slf: &Bound<'_, Self>) -> PyResult<Option<Py<Context>>> {
        let py = slf.py();
        with_ref(slf, |this| {
            this.otel_sampling_state_owner
                .as_ref()
                .map(|owner| owner.clone_ref(py))
        })
    }

    #[setter(_otel_sampling_state_owner)]
    fn set_otel_sampling_state_owner(
        slf: &Bound<'_, Self>,
        value: Option<Py<Context>>,
    ) -> PyResult<()> {
        with_mut(slf, |this| {
            std::mem::replace(&mut this.otel_sampling_state_owner, value)
        })
        .map(drop)
    }

    #[getter]
    pub(crate) fn get_sampling_priority<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        Self::get_metrics(slf)?.get_item(SAMPLING_PRIORITY_KEY)
    }

    #[setter]
    fn set_sampling_priority(
        slf: &Bound<'_, Self>,
        value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let metrics = Self::get_metrics(slf)?;
        match value {
            None => del_item_if_present(&metrics, SAMPLING_PRIORITY_KEY)?,
            Some(v) => metrics.set_item(SAMPLING_PRIORITY_KEY, v)?,
        }
        Ok(())
    }

    #[getter]
    fn get_dd_origin<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        Self::get_meta(slf)?.get_item(ORIGIN_KEY)
    }

    #[setter]
    fn set_dd_origin(slf: &Bound<'_, Self>, value: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let meta = Self::get_meta(slf)?;
        match value {
            None => del_item_if_present(&meta, ORIGIN_KEY)?,
            Some(v) => meta.set_item(ORIGIN_KEY, v)?,
        }
        Ok(())
    }

    #[getter]
    fn get_dd_user_id(slf: &Bound<'_, Self>) -> PyResult<Option<String>> {
        let meta = Self::get_meta(slf)?;
        let Some(item) = meta.get_item(USER_ID_KEY)? else {
            return Ok(None);
        };
        let encoded: String = item.extract()?;
        if encoded.is_empty() {
            return Ok(None);
        }
        let decoded = BASE64
            .decode(encoded.as_bytes())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let s = String::from_utf8(decoded).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Some(s))
    }

    #[setter]
    fn set_dd_user_id(slf: &Bound<'_, Self>, value: Option<&str>) -> PyResult<()> {
        let meta = Self::get_meta(slf)?;
        match value {
            None => del_item_if_present(&meta, USER_ID_KEY)?,
            Some(v) => meta.set_item(USER_ID_KEY, BASE64.encode(v.as_bytes()))?,
        }
        Ok(())
    }

    #[getter]
    #[allow(non_snake_case)]
    fn get__trace_id_64bits(slf: &Bound<'_, Self>) -> PyResult<Option<u128>> {
        with_ref(slf, |this| this.trace_id.map(|t| t & MAX_UINT_64BITS))
    }

    #[getter]
    #[allow(non_snake_case)]
    fn get__trace_flags(slf: &Bound<'_, Self>) -> PyResult<u8> {
        Self::trace_flags(slf)
    }

    #[getter]
    #[allow(non_snake_case)]
    fn get__traceflags(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(format!("{:02x}", Self::trace_flags(slf)?))
    }

    #[getter]
    #[allow(non_snake_case)]
    fn get__traceparent(slf: &Bound<'_, Self>) -> PyResult<String> {
        let py = slf.py();
        let (meta, trace_id, span_id) = with_ref(slf, |this| {
            (this.meta.bind(py).clone(), this.trace_id, this.span_id)
        })?;
        let tp: Option<String> = meta
            .get_item(W3C_TRACEPARENT_KEY)?
            .map(|v| v.extract::<String>())
            .transpose()?;
        let (Some(trace_id), Some(span_id)) = (trace_id, span_id) else {
            return Ok(tp.unwrap_or_default());
        };
        let trace_id_hex = match tp.as_deref() {
            Some(tp) if !tp.is_empty() => tp.split('-').nth(1).unwrap_or_default().to_string(),
            _ => format!("{:032x}", trace_id),
        };
        Ok(format!(
            "00-{}-{:016x}-{:02x}",
            trace_id_hex,
            span_id,
            Self::trace_flags(slf)?
        ))
    }

    #[getter]
    #[allow(non_snake_case)]
    fn get__tracestate(slf: &Bound<'_, Self>) -> PyResult<String> {
        Ok(Self::build_tracestate(slf, None)?.join(","))
    }

    #[pyo3(signature = (parent_id=None))]
    fn _tracestate_entries(
        slf: &Bound<'_, Self>,
        parent_id: Option<u128>,
    ) -> PyResult<Vec<(String, String)>> {
        Ok(Self::build_tracestate(slf, parent_id)?
            .into_iter()
            .map(|member| {
                let (key, value) = member.split_once('=').unwrap_or((&member, ""));
                (key.to_string(), value.to_string())
            })
            .collect())
    }

    /// Register the Python helpers that build_tracestate relies on.
    ///
    /// Python calls this once at import time, which also keeps the native code from
    /// importing anything later (Temporal sandbox, etc. may block imports). The first
    /// registration wins; later calls are ignored. Building a tracestate before any
    /// registration raises RuntimeError.
    #[staticmethod]
    fn _register_tracestate_helpers(
        w3c_get_dd_list_member: Py<PyAny>,
        w3c_build_tracestate_members: Py<PyAny>,
        normalize_otel_tracestate: Py<PyAny>,
        materialize_otel_sampling_decision: Py<PyAny>,
        tracestate_max_bytes: usize,
    ) {
        let _ = TRACESTATE_HELPERS.set(TracestateHelpers {
            w3c_get_dd_list_member,
            w3c_build_tracestate_members,
            normalize_otel_tracestate,
            materialize_otel_sampling_decision,
            tracestate_max_bytes,
        });
    }

    pub(crate) fn _publish_sampling_decision(
        slf: &Bound<'_, Self>,
        sampling_priority: Option<&Bound<'_, PyAny>>,
        sample_rate: f64,
        probabilistic_decision: bool,
    ) -> PyResult<()> {
        let otel_sampling_state = if probabilistic_decision && sample_rate > 0.0 {
            sample_rate
        } else {
            -1.0
        };
        let metrics = Self::get_metrics(slf)?;
        // Holds the replaced priority, so that it is dropped after the borrow below ends.
        let _replaced = metrics.get_item(SAMPLING_PRIORITY_KEY)?;
        // The priority is stored under the borrow that guards the ot= state, so that a
        // concurrent tracestate reader sees both parts of the decision or neither.
        Self::with_otel_sampling_state(slf, |state| {
            *state = Some(otel_sampling_state);
            match sampling_priority {
                Some(priority) => metrics.set_item(SAMPLING_PRIORITY_KEY, priority),
                None => del_item_if_present(&metrics, SAMPLING_PRIORITY_KEY),
            }
        })?
    }

    fn set_baggage_item(
        slf: &Bound<'_, Self>,
        key: &str,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        Self::get_baggage(slf)?.set_item(key, value)
    }

    fn get_baggage_item<'py>(
        slf: &Bound<'py, Self>,
        key: &str,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        Self::get_baggage(slf)?.get_item(key)
    }

    fn get_all_baggage_items<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyDict>> {
        Self::get_baggage(slf)
    }

    fn remove_baggage_item(slf: &Bound<'_, Self>, key: &str) -> PyResult<()> {
        del_item_if_present(&Self::get_baggage(slf)?, key)
    }

    fn remove_all_baggage_items(slf: &Bound<'_, Self>) -> PyResult<()> {
        Self::get_baggage(slf)?.clear();
        Ok(())
    }

    /// PERF: run once per child span. Constructs a plain `Context` directly via
    /// the Rust struct, bypassing any subclass `__new__`/`__init__`, and reuses
    /// the shared `_meta`/`_metrics`/`_baggage` references, trusting that this
    /// data has already been validated. This mirrors the previous Python
    /// implementation's `Context.__new__(Context)` behavior.
    #[pyo3(signature = (trace_id, span_id))]
    fn copy<'py>(
        slf: &Bound<'py, Self>,
        trace_id: &Bound<'py, PyAny>,
        span_id: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        Ok(Self::copy_native(
            slf,
            extract_trace_id(Some(trace_id)),
            extract_span_id(Some(span_id)),
        )?
        .into_any())
    }

    fn _with_baggage_item<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
        value: &Bound<'py, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let py = slf.py();
        let new_baggage = Self::get_baggage(slf)?.copy()?;
        new_baggage.set_item(key, value)?;
        let (trace_id, span_id, meta, metrics, otel_sampling_state_owner) =
            with_ref(slf, |this| {
                (
                    this.trace_id,
                    this.span_id,
                    this.meta.clone_ref(py),
                    this.metrics.clone_ref(py),
                    this.otel_sampling_state_owner
                        .as_ref()
                        .map(|owner| owner.clone_ref(py)),
                )
            })?;
        let otel_sampling_state_owner =
            otel_sampling_state_owner.unwrap_or_else(|| slf.clone().unbind());
        let cls = slf.get_type();
        let kwargs = PyDict::new(py);
        kwargs.set_item("trace_id", trace_id)?;
        kwargs.set_item("span_id", span_id)?;
        let new_ctx = cls.call((), Some(&kwargs))?;
        new_ctx.setattr("_meta", meta)?;
        new_ctx.setattr("_metrics", metrics)?;
        new_ctx.setattr("_baggage", new_baggage)?;
        new_ctx.setattr("_otel_sampling_state_owner", otel_sampling_state_owner)?;
        Ok(new_ctx.unbind())
    }

    fn __enter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        Ok(slf.clone())
    }

    #[pyo3(signature = (*_args))]
    fn __exit__(_slf: &Bound<'_, Self>, _args: &Bound<'_, PyTuple>) -> PyResult<()> {
        Ok(())
    }

    // NOTE: span_id/_reactivate are deliberately excluded. A Context compares equal
    // to any per-span copy() of itself (differing only in span_id) -- e.g.
    // Span.context builds one such copy per child span -- so equality here means
    // "same trace-level state", not "same span".
    fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if !other.is_instance_of::<Self>() {
            return Ok(false);
        }
        let other = other.cast::<Self>()?;

        if with_ref(slf, |this| this.trace_id)? != with_ref(other, |that| that.trace_id)? {
            return Ok(false);
        }
        if !Self::get_meta(slf)?.eq(Self::get_meta(other)?)? {
            return Ok(false);
        }
        if !Self::get_metrics(slf)?.eq(Self::get_metrics(other)?)? {
            return Ok(false);
        }
        if !Self::get_span_links(slf)?.eq(Self::get_span_links(other)?)? {
            return Ok(false);
        }
        if !Self::get_baggage(slf)?.eq(Self::get_baggage(other)?)? {
            return Ok(false);
        }
        Ok(
            with_ref(slf, |this| this.is_remote)? == with_ref(other, |that| that.is_remote)?
                && Self::effective_otel_sampling_state(slf)?
                    == Self::effective_otel_sampling_state(other)?,
        )
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let (trace_id, span_id, is_remote) =
            with_ref(slf, |this| (this.trace_id, this.span_id, this.is_remote))?;
        let meta = Self::get_meta(slf)?;
        let metrics = Self::get_metrics(slf)?;
        let span_links = Self::get_span_links(slf)?;
        let baggage = Self::get_baggage(slf)?;
        Ok(format!(
            "Context(trace_id={}, span_id={}, _meta={}, _metrics={}, _span_links={}, _baggage={}, _is_remote={})",
            trace_id.map_or_else(|| "None".to_string(), |v| v.to_string()),
            span_id.map_or_else(|| "None".to_string(), |v| v.to_string()),
            meta.repr()?,
            metrics.repr()?,
            span_links.repr()?,
            baggage.repr()?,
            if is_remote { "True" } else { "False" },
        ))
    }

    fn __hash__(slf: &Bound<'_, Self>) -> PyResult<isize> {
        let py = slf.py();
        match with_ref(slf, |this| this.trace_id)? {
            Some(t) => t.into_pyobject(py).expect("u128 into_pyobject").hash(),
            None => py.None().bind(py).hash(),
        }
    }

    fn __getstate__<'py>(slf: &Bound<'py, Self>) -> PyResult<ContextState<'py>> {
        let py = slf.py();
        let otel_sampling_state = Self::effective_otel_sampling_state(slf)?;
        let span_links = Self::get_span_links(slf)?;
        let baggage = Self::get_baggage(slf)?;
        with_ref(slf, |this| {
            (
                this.trace_id,
                this.span_id,
                this.meta.bind(py).clone(),
                this.metrics.bind(py).clone(),
                span_links,
                baggage,
                this.is_remote,
                this.reactivate,
                otel_sampling_state,
            )
        })
    }

    fn __setstate__(slf: &Bound<'_, Self>, state: &Bound<'_, PyTuple>) -> PyResult<()> {
        let trace_id: Option<u128> = state.get_item(0)?.extract()?;
        let span_id: Option<u128> = state.get_item(1)?.extract()?;
        let meta = state.get_item(2)?.extract::<Bound<'_, PyDict>>()?.unbind();
        let metrics = state.get_item(3)?.extract::<Bound<'_, PyDict>>()?.unbind();
        let span_links = Some(state.get_item(4)?.extract::<Bound<'_, PyList>>()?.unbind());
        let baggage = Some(state.get_item(5)?.extract::<Bound<'_, PyDict>>()?.unbind());
        let is_remote: bool = state.get_item(6)?.extract()?;
        let reactivate: bool = state.get_item(7)?.extract()?;
        let otel_sampling_state_data: Option<f64> = if state.len()? > 8 {
            state.get_item(8)?.extract()?
        } else {
            None
        };
        // Dropping the replaced references can run finalizers, so it happens after the borrow.
        let replaced = with_mut(slf, |this| {
            this.trace_id = trace_id;
            this.span_id = span_id;
            this.is_remote = is_remote;
            this.reactivate = reactivate;
            this.otel_sampling_state_data = otel_sampling_state_data;
            (
                std::mem::replace(&mut this.meta, meta),
                std::mem::replace(&mut this.metrics, metrics),
                std::mem::replace(&mut this.span_links, span_links),
                std::mem::replace(&mut this.baggage, baggage),
                this.otel_sampling_state_owner.take(),
            )
        })?;
        drop(replaced);
        Ok(())
    }

    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.meta)?;
        visit.call(&self.metrics)?;
        if let Some(d) = &self.baggage {
            visit.call(d)?;
        }
        if let Some(l) = &self.span_links {
            visit.call(l)?;
        }
        if let Some(owner) = &self.otel_sampling_state_owner {
            visit.call(owner)?;
        }
        Ok(())
    }

    fn __clear__(slf: &Bound<'_, Self>) -> PyResult<()> {
        with_mut(slf, std::mem::take).map(drop)
    }
}
