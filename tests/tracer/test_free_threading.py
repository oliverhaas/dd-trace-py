"""Spans and contexts that several threads use at once, and the GIL on free-threaded builds.

The threads only run in parallel on free-threaded builds, where the borrow helpers in
src/native/py_lock.rs make them wait for each other.
"""

import sysconfig
import threading
import time
from typing import Callable

import msgpack
import pytest

from ddtrace.constants import AUTO_KEEP
from ddtrace.constants import USER_KEEP
from ddtrace.internal.constants import SamplingMechanism
from ddtrace.internal.native._msgpack import packb
from ddtrace.internal.sampling import _set_sampling_tags
from ddtrace.propagation.http import HTTPPropagator
from ddtrace.trace import Context
from ddtrace.trace import Span


def _run_in_threads(targets: list[Callable[[int], object]], iterations: int = 300) -> list[BaseException]:
    """Call every target iterations times on its own thread and return what the calls raised.

    The list includes panics of the native code, which do not derive from Exception.
    """
    errors: list[BaseException] = []
    barrier = threading.Barrier(len(targets))

    def worker(target: Callable[[int], object]) -> None:
        barrier.wait()
        try:
            for n in range(iterations):
                target(n)
        except BaseException as e:
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(target,)) for target in targets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


def test_span_attributes_from_threads():
    span = Span("shared")
    writers = 4
    iterations = 300

    def writer(i: int) -> Callable[[int], None]:
        def write(n: int) -> None:
            span._set_attribute(f"tag.{i}.{n}", "value")
            span._set_attribute(f"metric.{i}.{n}", n)
            span._set_struct_tag(f"struct.{i}", {"n": n})

        return write

    targets: list[Callable[[int], object]] = [writer(i) for i in range(writers)]
    targets += [
        lambda n: span.get_tags(),
        lambda n: span.get_metrics(),
        lambda n: span.get_tag("tag.0.0"),
        lambda n: span._get_struct_tag("struct.0"),
    ]

    assert _run_in_threads(targets, iterations) == []
    assert len(span.get_tags()) == writers * iterations
    assert len(span.get_metrics()) == writers * iterations
    for i in range(writers):
        assert span._get_struct_tag(f"struct.{i}") == {"n": iterations - 1}


def test_span_attributes_from_dict_that_another_thread_grows():
    span = Span("shared")
    attributes: dict[str, str] = {}

    def grow(n: int) -> None:
        attributes[f"key.{n}"] = "value"

    assert _run_in_threads([grow, lambda n: span._set_attributes(attributes)], 2000) == []
    span._set_attributes(attributes)
    assert span.get_tags() == attributes


def test_context_shared_by_threads():
    """Child contexts and injected headers stay consistent while other threads sample and change the context."""
    parent = Span("parent")
    context = parent.context
    context.set_baggage_item("account", "1")
    children: list[Span] = []
    carriers: list[dict[str, str]] = []

    def child(n: int) -> None:
        span = Span("child", trace_id=parent.trace_id, parent_id=parent.span_id, context=context)
        span.context.sampling_priority
        span.finish()
        children.append(span)

    def inject(n: int) -> None:
        carrier: dict[str, str] = {}
        HTTPPropagator.inject(context, carrier)
        carriers.append(carrier)

    def sample(n: int) -> None:
        mechanism = SamplingMechanism.LOCAL_USER_TRACE_SAMPLING_RULE
        _set_sampling_tags(parent, True, 0.1, mechanism, probabilistic_decision=True)

    def set_origin(n: int) -> None:
        context.dd_origin = "synthetics" if n % 2 else None

    def change_baggage(n: int) -> None:
        context.set_baggage_item(f"key{n}", "value")
        context.remove_baggage_item(f"key{n}")

    assert _run_in_threads([child, child, inject, inject, sample, set_origin, change_baggage]) == []
    assert {carrier["x-datadog-parent-id"] for carrier in carriers} == {str(parent.span_id)}
    assert all("account=1" in carrier.get("baggage", "").split(",") for carrier in carriers)
    assert {span.context.sampling_priority for span in children} == {USER_KEEP}


def test_baggage_item_and_meta_struct_removed_by_several_threads():
    context = Context(trace_id=1, span_id=2)
    span = Span("shared")

    def set_and_remove(n: int) -> None:
        context.set_baggage_item("key", "value")
        context.remove_baggage_item("key")
        span._set_meta_struct("key", packb({"n": n}))
        span._remove_meta_struct("key")

    assert _run_in_threads([set_and_remove] * 4, 2000) == []
    assert context.get_baggage_item("key") is None
    assert span._get_meta_struct("key") is None


def test_packb_containers_that_another_thread_changes():
    items = list(range(8))
    entries = {n: n for n in items}
    packed: list[bytes] = []

    def change(n: int) -> None:
        items.append(n + 8)
        entries[n + 8] = n + 8
        del entries[items.pop(0)]

    def pack(n: int) -> None:
        packed.append(packb([items, entries]))

    assert _run_in_threads([change, pack], 2000) == []
    for data in packed:
        for container in msgpack.unpackb(data, strict_map_key=False):
            keys = list(container)
            assert keys == list(range(keys[0], keys[0] + len(keys)))


def test_span_finished_by_several_threads_runs_callbacks_once():
    finished: list[Span] = []
    spans = [Span("shared", on_finish=[finished.append]) for _ in range(2000)]

    def finish(n: int) -> None:
        spans[n].finish()

    assert _run_in_threads([finish] * 4, len(spans)) == []
    assert sorted(map(id, finished)) == sorted(map(id, spans))


def test_span_context_first_build_wins():
    """A build of a span's context that finishes after another build returns the stored context."""
    nested: list[Context] = []

    class ReentrantContext(Context):
        def copy(self, trace_id, span_id):
            if not nested:
                nested.append(self)
                nested[0] = span.context
            return super().copy(trace_id, span_id)

    span = Span("child", context=ReentrantContext(trace_id=1, span_id=2))

    context = span.context

    assert context is nested[0]
    assert span.context is context


def test_span_trace_id_finalizer_reads_span():
    """The finalizer of a replaced trace id object runs when the span can be read again."""
    seen: list[int] = []

    class TraceId(int):
        def __del__(self) -> None:
            seen.append(span.trace_id)

    span = Span("operation", trace_id=TraceId(5))

    span.trace_id = 7

    assert seen == [7]


def test_context_keeps_decision_published_during_tracestate_build():
    """A manual decision that arrives while the tracestate is built removes the threshold on the next build."""
    republished: list[bool] = []

    class Meta(dict):
        def __setitem__(self, key: str, value: str) -> None:
            super().__setitem__(key, value)
            if not republished:
                republished.append(True)
                context._publish_sampling_decision(USER_KEEP, 1.0, False)

    context = Context(trace_id=1, span_id=2, meta=Meta())
    context._publish_sampling_decision(AUTO_KEEP, 0.25, True)

    assert "th:" in context._tracestate
    assert "th:" not in context._tracestate


def test_span_write_under_a_read_on_the_same_thread_fails_at_once():
    """The hash of a key runs while get_tags borrows the span, and writes to the span from there."""
    errors: list[RuntimeError] = []

    class Key(str):
        def __hash__(self) -> int:
            try:
                span._set_attribute("nested", "value")
            except RuntimeError as e:
                errors.append(e)
            return super().__hash__()

    span = Span("operation")
    span._set_attribute(Key("key"), "value")

    started = time.monotonic()
    tags = span.get_tags()
    elapsed = time.monotonic() - started

    assert tags == {"key": "value"}
    assert [str(e) for e in errors] == ["Already borrowed"]
    assert elapsed < 1


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="with the GIL the write fails at once")
def test_span_write_waits_for_a_read_on_another_thread():
    """The hash of a key blocks while get_tags borrows the span, until the writer has started to wait."""
    inside = threading.Event()
    release = threading.Event()

    class Key(str):
        def __hash__(self) -> int:
            inside.set()
            release.wait(10)
            return super().__hash__()

    span = Span("operation")
    span._set_attribute(Key("key"), "value")
    reader = threading.Thread(target=span.get_tags)
    writer = threading.Thread(target=span._set_attribute, args=("written", "value"))

    reader.start()
    inside.wait(10)
    writer.start()
    writer.join(0.3)
    waiting = writer.is_alive()
    release.set()
    reader.join()
    writer.join()

    assert waiting
    assert span.get_tag("written") == "value"


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="needs a free-threaded build")
@pytest.mark.subprocess(env=dict(PYTHON_GIL=None), out="OK\n", err=None)
def test_tracing_keeps_the_gil_disabled():
    import sys

    import ddtrace.auto  # noqa: F401
    from ddtrace.trace import tracer

    with tracer.trace("operation") as span:
        span.set_tag("key", "value")

    assert not sys._is_gil_enabled()

    print("OK")
