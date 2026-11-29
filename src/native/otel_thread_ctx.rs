use crate::context::Context;
use crate::py_lock::with_ref;
use crate::span::SpanData;
use libdd_otel_thread_ctx::linux::OwnedThreadContext;
use pyo3::prelude::*;

const UNKNOWN_LOCAL_ROOT_SPAN_ID: u64 = 0;

fn update_thread_context(trace_id: u128, span_id: u64, trace_flags: u8, local_root_span_id: u64) {
    OwnedThreadContext::update(
        trace_id.to_be_bytes(),
        span_id.to_be_bytes(),
        trace_flags,
        local_root_span_id.to_be_bytes(),
        &[],
    );
}

fn trace_flags(context: &Bound<'_, Context>) -> PyResult<u8> {
    let priority = if context.is_exact_instance_of::<Context>() {
        Context::get_sampling_priority(context)?
    } else {
        Some(context.getattr("sampling_priority")?)
    };
    match priority {
        Some(priority) if !priority.is_none() => Ok(priority.gt(0)? as u8),
        _ => Ok(0),
    }
}

fn update_from_span(span: &Bound<'_, SpanData>) -> PyResult<()> {
    let py = span.py();
    let (local_root, trace_id, span_id) = with_ref(span, |s| {
        (
            s._local_root.as_ref().map(|root| root.clone_ref(py)),
            s.trace_id,
            s.span_id,
        )
    })?;
    let local_root = local_root.map_or_else(|| span.clone(), |root| root.into_bound(py));
    let context = SpanData::get_context(&local_root)?;
    let trace_flags = trace_flags(&context)?;
    let local_root_span_id = with_ref(&local_root, |root| root.span_id)?;
    update_thread_context(trace_id, span_id, trace_flags, local_root_span_id);
    Ok(())
}

fn update_from_context(context: &Bound<'_, Context>) -> PyResult<()> {
    let trace_flags = trace_flags(context)?;
    let (trace_id, span_id) = with_ref(context, |c| (c.trace_id, c.span_id))?;
    let Some(trace_id) = trace_id.filter(|trace_id| *trace_id != 0) else {
        OwnedThreadContext::detach();
        return Ok(());
    };
    let Some(span_id) = span_id
        .filter(|span_id| *span_id != 0)
        .and_then(|span_id| u64::try_from(span_id).ok())
    else {
        OwnedThreadContext::detach();
        return Ok(());
    };

    update_thread_context(trace_id, span_id, trace_flags, UNKNOWN_LOCAL_ROOT_SPAN_ID);
    Ok(())
}

#[pyfunction]
pub fn sync_otel_thread_context(ctx: &Bound<'_, PyAny>) -> PyResult<()> {
    let result = if let Ok(span) = ctx.cast::<SpanData>() {
        update_from_span(span)
    } else if let Ok(context) = ctx.cast::<Context>() {
        update_from_context(context)
    } else {
        OwnedThreadContext::detach();
        Ok(())
    };
    // Listener errors can be suppressed by the event hub, so clear stale TLS first.
    if result.is_err() {
        OwnedThreadContext::detach();
    }
    result
}
