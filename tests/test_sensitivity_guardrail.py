import asyncio
import importlib.util
import pathlib
import sys
import types

import pytest


# Provide minimal stubs only when running outside the LiteLLM container.
if "fastapi" not in sys.modules:
    try:
        import fastapi  # noqa: F401
    except ImportError:
        fastapi_stub = types.ModuleType("fastapi")

        class HTTPException(Exception):
            def __init__(self, status_code: int, detail: str = ""):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        fastapi_stub.HTTPException = HTTPException
        sys.modules["fastapi"] = fastapi_stub

if "litellm.integrations.custom_logger" not in sys.modules:
    try:
        import litellm.integrations.custom_logger  # noqa: F401
    except ImportError:
        litellm_mod = types.ModuleType("litellm")
        integrations_mod = types.ModuleType("litellm.integrations")
        custom_logger_mod = types.ModuleType("litellm.integrations.custom_logger")

        class CustomLogger:
            pass

        custom_logger_mod.CustomLogger = CustomLogger
        sys.modules["litellm"] = litellm_mod
        sys.modules["litellm.integrations"] = integrations_mod
        sys.modules["litellm.integrations.custom_logger"] = custom_logger_mod

if "opentelemetry.trace" not in sys.modules:
    try:
        import opentelemetry.trace  # noqa: F401
    except ImportError:
        from contextlib import contextmanager
        from enum import Enum

        otel_mod = types.ModuleType("opentelemetry")
        trace_mod = types.ModuleType("opentelemetry.trace")

        class StatusCode(Enum):
            UNSET = 0
            OK = 1
            ERROR = 2

        class Status:
            def __init__(self, status_code, description=None):
                self.status_code = status_code
                self.description = description

        class _NoopSpan:
            def set_attribute(self, key, value):
                pass

            def set_status(self, status):
                pass

            def record_exception(self, exc):
                pass

        class _NoopTracer:
            @contextmanager
            def start_as_current_span(self, *args, **kwargs):
                yield _NoopSpan()

        trace_mod.StatusCode = StatusCode
        trace_mod.Status = Status
        trace_mod.get_tracer = lambda _name: _NoopTracer()
        otel_mod.trace = trace_mod
        sys.modules["opentelemetry"] = otel_mod
        sys.modules["opentelemetry.trace"] = trace_mod

MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "sensitivity_guardrail.py"
SPEC = importlib.util.spec_from_file_location("sensitivity_guardrail", MODULE_PATH)
sg = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sg)

HTTPException = sys.modules["fastapi"].HTTPException


def _run_hook(data: dict, call_type: str = "completion") -> dict:
    return asyncio.run(sg.proxy_handler_instance.async_pre_call_hook(None, None, data, call_type))


@pytest.fixture(autouse=True)
def reset_state(monkeypatch):
    sg._STICKY_SESSIONS.clear()
    monkeypatch.delenv("SIMULATE_CLASSIFIER_FAILURE", raising=False)
    monkeypatch.setattr(sg, "TARGET_MODEL", "local-doc-analyst")
    monkeypatch.setattr(sg, "STICKY_SESSION_ROUTING", True)
    monkeypatch.setattr(sg, "STICKY_SESSION_TTL_SECONDS", 3600)
    monkeypatch.setattr(sg, "STICKY_SESSION_MAX_ENTRIES", 1024)
    monkeypatch.setattr(sg, "STICKY_FALLBACK_TO_USER", False)
    monkeypatch.setattr(sg, "ROUTE_NON_TEXT_LOCAL", True)
    monkeypatch.setattr(sg, "STRICT_SIN_LUHN", True)


def test_clean_prompt_stays_on_cloud():
    data = {
        "model": "cloud-frontier",
        "messages": [{"role": "user", "content": "Explain TCP slow start"}],
    }
    result = _run_hook(data)
    assert result["model"] == "cloud-frontier"


@pytest.mark.parametrize(
    "prompt",
    [
        "How do I call math.sin(x) in Python?",
        "resp = requests.get(url); return resp.json()",
        "SELECT * FROM orders t1 JOIN items t2 ON t1.id = t2.order_id",
        "Order ID 987654321 shipped",
    ],
)
def test_coding_and_non_luhn_digits_do_not_false_positive(prompt):
    data = {
        "model": "cloud-flash",
        "messages": [{"role": "user", "content": prompt}],
    }
    result = _run_hook(data)
    assert result["model"] == "cloud-flash"


@pytest.mark.parametrize(
    "sin_text",
    [
        "Check 046-454-286",
        "Check 046 454 286",
        "Check 046454286",
    ],
)
def test_luhn_valid_sin_reroutes_without_keywords(sin_text):
    data = {
        "model": "cloud-frontier",
        "messages": [{"role": "user", "content": sin_text}],
    }
    result = _run_hook(data)
    assert result["model"] == "local-doc-analyst"


def test_non_luhn_sin_strict_mode_vs_keyword():
    no_kw = {
        "model": "cloud-frontier",
        "messages": [{"role": "user", "content": "Ref 123-456-789"}],
    }
    assert _run_hook(no_kw)["model"] == "cloud-frontier"

    with_kw = {
        "model": "cloud-frontier",
        "messages": [{"role": "user", "content": "My CRA SIN is 123-456-789"}],
    }
    assert _run_hook(with_kw)["model"] == "local-doc-analyst"


@pytest.mark.parametrize(
    "bn_text",
    [
        "Account 123456789RC0001",
        "Account 123456789 RT 0001",
    ],
)
def test_cra_business_number_reroutes(bn_text):
    data = {
        "model": "cloud-frontier",
        "messages": [{"role": "user", "content": bn_text}],
    }
    assert _run_hook(data)["model"] == "local-doc-analyst"


@pytest.mark.parametrize(
    "term",
    [
        "T4A",
        "T5008",
        "T776",
        "T2125",
        "my t4 slip",
        "my sin number",
        "sin: redacted",
        "sin # 123",
        "sin no. 123",
        "sin no 123",
        "RESP",
        "CRA",
        "NOA",
        "RRSP",
    ],
)
def test_expanded_tax_terms_reroute(term):
    data = {
        "model": "cloud-flash",
        "messages": [{"role": "user", "content": f"Please review {term}"}],
    }
    assert _run_hook(data)["model"] == "local-doc-analyst"


def test_multimodal_content_reroutes_to_local():
    data = {
        "model": "cloud-frontier",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize this image."},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                    },
                ],
            }
        ],
    }
    assert _run_hook(data)["model"] == "local-doc-analyst"


def test_tool_calls_prompt_and_embeddings_input_reroute():
    tool_data = {
        "model": "cloud-frontier",
        "messages": [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "arguments": '{"id": "046-454-286"}',
                        },
                    }
                ],
            }
        ],
    }
    assert _run_hook(tool_data)["model"] == "local-doc-analyst"

    prompt_data = {"model": "cloud-flash", "prompt": "Summarize my T4 slip"}
    assert _run_hook(prompt_data, call_type="text_completion")["model"] == "local-doc-analyst"

    embed_data = {"model": "cloud-flash", "input": ["Explain RRSP deduction limit"]}
    assert _run_hook(embed_data, call_type="embeddings")["model"] == "local-doc-analyst"


def test_sticky_sessions_scoping_and_isolation():
    first = {
        "model": "cloud-frontier",
        "metadata": {"session_id": "sess-1"},
        "messages": [{"role": "user", "content": "Check my NOA"}],
    }
    assert _run_hook(first)["model"] == "local-doc-analyst"

    follow_up = {
        "model": "cloud-frontier",
        "metadata": {"session_id": "sess-1"},
        "messages": [{"role": "user", "content": "Now summarize paragraph two."}],
    }
    assert _run_hook(follow_up)["model"] == "local-doc-analyst"

    other_session = {
        "model": "cloud-frontier",
        "metadata": {"session_id": "sess-2"},
        "messages": [{"role": "user", "content": "Explain TCP slow start"}],
    }
    assert _run_hook(other_session)["model"] == "cloud-frontier"

    chat_id_first = {
        "model": "cloud-frontier",
        "metadata": {"chat_id": "chat-42"},
        "messages": [{"role": "user", "content": "Check 046-454-286"}],
    }
    assert _run_hook(chat_id_first)["model"] == "local-doc-analyst"

    chat_id_follow_up = {
        "model": "cloud-frontier",
        "metadata": {"chat_id": "chat-42"},
        "messages": [{"role": "user", "content": "Thanks, what is next?"}],
    }
    assert _run_hook(chat_id_follow_up)["model"] == "local-doc-analyst"


def test_user_field_does_not_pin_by_default():
    first = {
        "model": "cloud-frontier",
        "user": "user-123",
        "messages": [{"role": "user", "content": "Check my CRA account"}],
    }
    assert _run_hook(first)["model"] == "local-doc-analyst"

    follow_up = {
        "model": "cloud-frontier",
        "user": "user-123",
        "messages": [{"role": "user", "content": "Explain TCP slow start"}],
    }
    assert _run_hook(follow_up)["model"] == "cloud-frontier"


def test_sticky_session_ttl_expiry(monkeypatch):
    fake_time = [100.0]
    monkeypatch.setattr(sg.time, "monotonic", lambda: fake_time[0])
    monkeypatch.setattr(sg, "STICKY_SESSION_TTL_SECONDS", 60)

    first = {
        "model": "cloud-frontier",
        "metadata": {"session_id": "sess-ttl"},
        "messages": [{"role": "user", "content": "Review T4A"}],
    }
    assert _run_hook(first)["model"] == "local-doc-analyst"

    fake_time[0] = 161.0
    follow_up = {
        "model": "cloud-frontier",
        "metadata": {"session_id": "sess-ttl"},
        "messages": [{"role": "user", "content": "Explain DNS"}],
    }
    assert _run_hook(follow_up)["model"] == "cloud-frontier"
    assert "sess-ttl" not in sg._STICKY_SESSIONS


def test_sticky_session_capacity_evicts_oldest(monkeypatch):
    fake_time = [100.0]
    monkeypatch.setattr(sg.time, "monotonic", lambda: fake_time[0])
    monkeypatch.setattr(sg, "STICKY_SESSION_MAX_ENTRIES", 2)

    for sid in ("s1", "s2", "s3"):
        fake_time[0] += 1.0
        _run_hook(
            {
                "model": "cloud-frontier",
                "metadata": {"session_id": sid},
                "messages": [{"role": "user", "content": "Check NOA"}],
            }
        )

    assert "s1" not in sg._STICKY_SESSIONS
    assert "s2" in sg._STICKY_SESSIONS
    assert "s3" in sg._STICKY_SESSIONS


def test_fault_injection_returns_503(monkeypatch):
    monkeypatch.setenv("SIMULATE_CLASSIFIER_FAILURE", "true")
    with pytest.raises(HTTPException) as exc_info:
        _run_hook(
            {
                "model": "cloud-frontier",
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
    assert exc_info.value.status_code == 503


def test_unexpected_internal_error_fails_closed_503(monkeypatch):
    # Malformed non-dict message entry triggers TypeError inside _inspect_payload
    with pytest.raises(HTTPException) as exc_info:
        _run_hook(
            {
                "model": "cloud-frontier",
                "messages": ["not-a-dict"],
            }
        )
    assert exc_info.value.status_code == 503

    def boom(_data):
        raise RuntimeError("boom")

    monkeypatch.setattr(sg.proxy_handler_instance, "_inspect_payload", boom)
    with pytest.raises(HTTPException) as exc_info2:
        _run_hook(
            {
                "model": "cloud-frontier",
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
    assert exc_info2.value.status_code == 503


def test_audit_logs_do_not_leak_pii(capsys):
    secret_sin = "046-454-286"
    secret_phrase = "unique-sensitive-note-xyz"
    data = {
        "model": "cloud-frontier",
        "metadata": {"session_id": "sess-secret-id"},
        "messages": [{"role": "user", "content": f"{secret_phrase} {secret_sin}"}],
    }
    assert _run_hook(data)["model"] == "local-doc-analyst"

    captured = capsys.readouterr()
    assert secret_sin not in captured.out
    assert secret_phrase not in captured.out
    assert "sess-secret-id" not in captured.out
    assert "reason=sin_luhn" in captured.out


class _RecordingSpan:
    def __init__(self, name: str, kwargs: dict):
        self.name = name
        self.kwargs = kwargs
        self.attributes: dict = {}
        self.status = None
        self.recorded_exceptions: list = []
        self.closed = False

    def set_attribute(self, key, value):
        self.attributes[key] = value

    def set_status(self, status):
        self.status = status

    def record_exception(self, exc):
        self.recorded_exceptions.append(exc)


class _RecordingTracer:
    def __init__(self):
        self.spans: list[_RecordingSpan] = []

    def start_as_current_span(self, name, **kwargs):
        span = _RecordingSpan(name, kwargs)
        self.spans.append(span)

        class _Ctx:
            def __enter__(self_inner):
                return span

            def __exit__(self_inner, exc_type, exc, tb):
                span.closed = True
                return False

        return _Ctx()


def test_otel_span_allow_path(monkeypatch):
    fake_tracer = _RecordingTracer()
    monkeypatch.setattr(sg, "tracer", fake_tracer)

    data = {
        "model": "cloud-frontier",
        "messages": [{"role": "user", "content": "Explain TCP slow start"}],
    }
    assert _run_hook(data, call_type="completion")["model"] == "cloud-frontier"

    assert len(fake_tracer.spans) == 1
    span = fake_tracer.spans[0]
    assert span.name == "sensitivity_airlock"
    assert span.kwargs.get("record_exception") is False
    assert span.kwargs.get("set_status_on_exception") is False
    assert span.attributes == {
        "airlock.requested_model": "cloud-frontier",
        "airlock.call_type": "completion",
        "airlock.decision": "allow",
        "airlock.rule_category": "none",
        "airlock.routed_model": "cloud-frontier",
    }
    assert span.status is None
    assert span.closed is True
    assert span.recorded_exceptions == []


def test_otel_span_sensitive_reroute_no_pii(monkeypatch):
    fake_tracer = _RecordingTracer()
    monkeypatch.setattr(sg, "tracer", fake_tracer)

    secret_sin = "046-454-286"
    secret_phrase = "unique-sensitive-note-xyz"
    secret_session = "sess-secret-id"
    data = {
        "model": "cloud-frontier",
        "metadata": {"session_id": secret_session},
        "messages": [{"role": "user", "content": f"{secret_phrase} {secret_sin}"}],
    }
    assert _run_hook(data)["model"] == "local-doc-analyst"

    span = fake_tracer.spans[0]
    assert span.attributes == {
        "airlock.requested_model": "cloud-frontier",
        "airlock.call_type": "completion",
        "airlock.decision": "reroute_local",
        "airlock.rule_category": "sin_luhn",
        "airlock.routed_model": "local-doc-analyst",
    }
    assert span.status is None
    assert span.closed is True
    serialized = repr(span.attributes)
    assert secret_sin not in serialized
    assert secret_phrase not in serialized
    assert secret_session not in serialized


def test_otel_span_sticky_session_reroute(monkeypatch):
    fake_tracer = _RecordingTracer()
    monkeypatch.setattr(sg, "tracer", fake_tracer)

    session_id = "sess-sticky-otel"
    _run_hook(
        {
            "model": "cloud-frontier",
            "metadata": {"session_id": session_id},
            "messages": [{"role": "user", "content": "Check my NOA"}],
        }
    )
    _run_hook(
        {
            "model": "cloud-frontier",
            "metadata": {"session_id": session_id},
            "messages": [{"role": "user", "content": "Summarize paragraph two."}],
        }
    )

    assert len(fake_tracer.spans) == 2
    span = fake_tracer.spans[1]
    assert span.attributes == {
        "airlock.requested_model": "cloud-frontier",
        "airlock.call_type": "completion",
        "airlock.decision": "reroute_local",
        "airlock.rule_category": "sticky_session",
        "airlock.routed_model": "local-doc-analyst",
    }
    assert span.status is None
    assert span.closed is True
    assert session_id not in repr(span.attributes)


def test_otel_span_fault_injection_fail_closed(monkeypatch):
    fake_tracer = _RecordingTracer()
    monkeypatch.setattr(sg, "tracer", fake_tracer)
    monkeypatch.setenv("SIMULATE_CLASSIFIER_FAILURE", "true")

    with pytest.raises(HTTPException) as exc_info:
        _run_hook(
            {
                "model": "cloud-frontier",
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
    assert exc_info.value.status_code == 503

    assert len(fake_tracer.spans) == 1
    span = fake_tracer.spans[0]
    assert span.attributes["airlock.decision"] == "fail_closed"
    assert span.attributes["airlock.rule_category"] == "fault_injected"
    assert span.status is not None
    assert span.status.status_code == sg.StatusCode.ERROR
    assert span.recorded_exceptions == []
    assert span.closed is True


def test_otel_span_classifier_exception_fail_closed_no_pii(monkeypatch):
    fake_tracer = _RecordingTracer()
    monkeypatch.setattr(sg, "tracer", fake_tracer)

    def boom(_data):
        raise RuntimeError("boom 046-454-286 secret-text")

    monkeypatch.setattr(sg.proxy_handler_instance, "_inspect_payload", boom)
    with pytest.raises(HTTPException) as exc_info:
        _run_hook(
            {
                "model": "cloud-frontier",
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
    assert exc_info.value.status_code == 503

    assert len(fake_tracer.spans) == 1
    span = fake_tracer.spans[0]
    assert span.attributes["airlock.decision"] == "fail_closed"
    assert span.attributes["airlock.rule_category"] == "classifier_error"
    assert span.status is not None
    assert span.status.status_code == sg.StatusCode.ERROR
    assert span.status.description == "airlock_exception"
    assert span.recorded_exceptions == []
    assert span.closed is True
    serialized = repr(span.attributes) + repr(span.status.description)
    assert "046-454-286" not in serialized
    assert "secret-text" not in serialized
