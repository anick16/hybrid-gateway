import json
import os
import re
import time
from collections import OrderedDict
from typing import Any, Literal, Optional, Tuple

from fastapi import HTTPException
from litellm.integrations.custom_logger import CustomLogger
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

tracer = trace.get_tracer("sensitivity_airlock")

# Configuration (env-overridable; preserves existing PoC defaults)
TARGET_MODEL = os.getenv("AIRLOCK_TARGET_MODEL", "local-doc-analyst")
STICKY_SESSION_ROUTING = os.getenv("AIRLOCK_STICKY_ROUTING", "true").lower() == "true"
STICKY_SESSION_TTL_SECONDS = int(os.getenv("AIRLOCK_STICKY_TTL_SECONDS", "3600"))
STICKY_SESSION_MAX_ENTRIES = int(os.getenv("AIRLOCK_STICKY_MAX_ENTRIES", "1024"))
STICKY_FALLBACK_TO_USER = os.getenv("AIRLOCK_STICKY_FALLBACK_TO_USER", "false").lower() == "true"
ROUTE_NON_TEXT_LOCAL = os.getenv("AIRLOCK_ROUTE_NON_TEXT_LOCAL", "true").lower() == "true"
STRICT_SIN_LUHN = os.getenv("AIRLOCK_STRICT_SIN_LUHN", "true").lower() == "true"

# Consistent separators: 123-456-789, 123 456 789, or 123456789 (not mixed)
SIN_CANDIDATE_PATTERN = re.compile(r"(?<!\d)(\d{3})([- ]?)(\d{3})\2(\d{3})(?!\d)")

# Canadian CRA Business Numbers with program account suffixes (e.g. 123456789RC0001, 123456789 RT 0001)
BN_PATTERN = re.compile(
    r"(?<!\d)\d{9}\s?(?:RC|RT|RP|RM|RZ|RD|RE|RR)\s?\d{4}\b",
    re.IGNORECASE,
)

# Multi-word phrases, unambiguous tax forms, and contextual lowercase forms
SENSITIVE_TERMS_CI = re.compile(
    r"\b(?:"
    r"Canada Revenue Agency|"
    r"Social Insurance Number|"
    r"Notice of Assessment|"
    r"business number|"
    r"RRSP|FHSA|TFSA|"
    r"T4A|T4RSP|T4RIF|T5008|T2125|T776|T2202|RC62|"
    r"GST/HST|HST number|"
    r"(?:t1|t2|t4|t5)\s+(?:slip|slips|return|returns|form|forms|general|summary|statement|income|tax|box|boxes)"
    r")\b",
    re.IGNORECASE,
)

# Contextual lowercase SIN prefixes (kept separate so trailing punctuation needs no word boundary)
SIN_PREFIX_PATTERN = re.compile(
    r"\bsin\s*(?:(?:number|no)\b|no\.|#|:(?=\s|\d|$))",
    re.IGNORECASE,
)

# Short acronyms matched case-sensitively to avoid coding false positives (e.g. math.sin, resp, SQL alias t1)
SENSITIVE_ACRONYMS_CS = re.compile(r"\b(?:CRA|SIN|NOA|RESP|T1|T4|T5)\b")

_TEXT_BLOCK_TYPES = {"text", "input_text"}
# Maps session_key -> expiry monotonic timestamp
_STICKY_SESSIONS: "OrderedDict[str, float]" = OrderedDict()


def _is_valid_sin_luhn(digits: str) -> bool:
    if len(digits) != 9 or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(digits):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _has_sin(text: str) -> bool:
    for match in SIN_CANDIDATE_PATTERN.finditer(text):
        digits = f"{match.group(1)}{match.group(3)}{match.group(4)}"
        if not STRICT_SIN_LUHN or _is_valid_sin_luhn(digits):
            return True
    return False


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


class SensitivityAirlock(CustomLogger):
    def _inspect_content_blocks(self, content: Any, parts: list) -> bool:
        has_non_text = False
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") in _TEXT_BLOCK_TYPES:
                    parts.append(str(block.get("text") or ""))
                elif isinstance(block, str):
                    parts.append(block)
                else:
                    has_non_text = True
        elif content is not None:
            has_non_text = True
        return has_non_text

    def _inspect_payload(self, data: dict) -> Tuple[str, bool]:
        parts: list = []
        has_non_text = False

        instructions = data.get("instructions")
        if isinstance(instructions, str):
            parts.append(instructions)

        messages = data.get("messages")
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    raise TypeError("message entry must be a dict")
                if self._inspect_content_blocks(msg.get("content"), parts):
                    has_non_text = True
                if msg.get("images") or msg.get("attachments"):
                    has_non_text = True
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            fn = tc.get("function") or {}
                            if isinstance(fn, dict):
                                if fn.get("name"):
                                    parts.append(_stringify(fn.get("name")))
                                if fn.get("arguments") is not None:
                                    parts.append(_stringify(fn.get("arguments")))
                function_call = msg.get("function_call")
                if isinstance(function_call, dict):
                    if function_call.get("name"):
                        parts.append(_stringify(function_call.get("name")))
                    if function_call.get("arguments") is not None:
                        parts.append(_stringify(function_call.get("arguments")))

        prompt = data.get("prompt")
        if isinstance(prompt, str):
            parts.append(prompt)
        elif isinstance(prompt, list):
            for item in prompt:
                if isinstance(item, str):
                    parts.append(item)

        input_val = data.get("input")
        if isinstance(input_val, str):
            parts.append(input_val)
        elif isinstance(input_val, list):
            for item in input_val:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    if "content" in item:
                        if self._inspect_content_blocks(item.get("content"), parts):
                            has_non_text = True
                    elif item.get("type") in _TEXT_BLOCK_TYPES:
                        parts.append(str(item.get("text") or ""))
                    elif "text" in item and isinstance(item.get("text"), str) and "type" not in item:
                        parts.append(item["text"])
                    else:
                        has_non_text = True
                elif item is not None:
                    has_non_text = True

        return "\n".join(parts), has_non_text

    def _session_key(self, data: dict) -> Optional[str]:
        meta = data.get("metadata")
        key = None
        if isinstance(meta, dict):
            key = meta.get("session_id") or meta.get("chat_id") or meta.get("conversation_id")
        if not key:
            key = data.get("session_id")
        if not key and STICKY_FALLBACK_TO_USER:
            key = data.get("user")
        if key is None or key == "":
            return None
        return str(key)

    def _prune_sticky_sessions(self, now: float) -> None:
        expired = [k for k, exp in _STICKY_SESSIONS.items() if exp <= now]
        for k in expired:
            del _STICKY_SESSIONS[k]

    def _is_sticky(self, session_id: str, now: float) -> bool:
        self._prune_sticky_sessions(now)
        exp = _STICKY_SESSIONS.get(session_id)
        if exp is None:
            return False
        if exp <= now:
            del _STICKY_SESSIONS[session_id]
            return False
        _STICKY_SESSIONS.move_to_end(session_id)
        _STICKY_SESSIONS[session_id] = now + STICKY_SESSION_TTL_SECONDS
        return True

    def _pin_session(self, session_id: str, now: float) -> None:
        self._prune_sticky_sessions(now)
        if session_id in _STICKY_SESSIONS:
            _STICKY_SESSIONS.move_to_end(session_id)
        elif STICKY_SESSION_MAX_ENTRIES > 0:
            while len(_STICKY_SESSIONS) >= STICKY_SESSION_MAX_ENTRIES:
                _STICKY_SESSIONS.popitem(last=False)
        else:
            return
        _STICKY_SESSIONS[session_id] = now + STICKY_SESSION_TTL_SECONDS

    def _classify(self, data: dict) -> Optional[str]:
        text, has_non_text = self._inspect_payload(data)
        if ROUTE_NON_TEXT_LOCAL and has_non_text:
            return "non_text_content"
        if _has_sin(text):
            return "sin_luhn"
        if BN_PATTERN.search(text):
            return "business_number"
        if (
            SENSITIVE_TERMS_CI.search(text)
            or SIN_PREFIX_PATTERN.search(text)
            or SENSITIVE_ACRONYMS_CS.search(text)
        ):
            return "sensitive_term"
        return None

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict,
        call_type: Literal[
            "completion",
            "text_completion",
            "embeddings",
            "image_generation",
            "moderation",
            "audio_transcription",
        ],
    ) -> Optional[dict]:
        with tracer.start_as_current_span(
            "sensitivity_airlock",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            original_model = data.get("model") if isinstance(data, dict) else None
            requested_model = original_model or "unknown"
            span.set_attribute("airlock.requested_model", str(requested_model))
            span.set_attribute("airlock.call_type", str(call_type))

            # Fault-injection toggle (Test B): fail closed with HTTP 503
            if os.getenv("SIMULATE_CLASSIFIER_FAILURE", "false").lower() == "true":
                span.set_attribute("airlock.decision", "fail_closed")
                span.set_attribute("airlock.rule_category", "fault_injected")
                span.set_status(Status(StatusCode.ERROR, "fail_closed"))
                print(
                    "[sensitivity-airlock] fail_closed reason=fault_injected status=503",
                    flush=True,
                )
                raise HTTPException(
                    status_code=503,
                    detail="Sensitivity classifier unavailable; request failed closed with zero cloud egress.",
                )

            try:
                now = time.monotonic()
                session_id = self._session_key(data)

                decision = "allow"
                rule_category = "none"
                routed_model = requested_model

                if STICKY_SESSION_ROUTING and session_id and self._is_sticky(session_id, now):
                    data["model"] = TARGET_MODEL
                    decision = "reroute_local"
                    rule_category = "sticky_session"
                    routed_model = TARGET_MODEL
                    if original_model != TARGET_MODEL:
                        print(
                            f"[sensitivity-airlock] reroute reason=sticky_session original_model={original_model} target_model={TARGET_MODEL} sticky=true",
                            flush=True,
                        )
                else:
                    reason = self._classify(data)
                    if reason is not None:
                        data["model"] = TARGET_MODEL
                        decision = "reroute_local"
                        rule_category = reason
                        routed_model = TARGET_MODEL
                        pinned = bool(STICKY_SESSION_ROUTING and session_id)
                        if pinned:
                            self._pin_session(session_id, now)
                        print(
                            f"[sensitivity-airlock] reroute reason={reason} original_model={original_model} target_model={TARGET_MODEL} sticky={str(pinned).lower()}",
                            flush=True,
                        )

                span.set_attribute("airlock.decision", decision)
                span.set_attribute("airlock.rule_category", rule_category)
                span.set_attribute("airlock.routed_model", str(routed_model))

                # Leave span status UNSET on normal allow/reroute; only mark ERROR on hard blocks or faults
                if decision in ("block", "fail_closed"):
                    span.set_status(Status(StatusCode.ERROR, decision))

                return data
            except HTTPException:
                span.set_attribute("airlock.decision", "fail_closed")
                span.set_status(Status(StatusCode.ERROR, "airlock_exception"))
                raise
            except Exception as exc:
                # Do NOT call span.record_exception(exc) — exception text could echo prompt snippets
                span.set_attribute("airlock.decision", "fail_closed")
                span.set_attribute("airlock.rule_category", "classifier_error")
                span.set_status(Status(StatusCode.ERROR, "airlock_exception"))
                print(
                    f"[sensitivity-airlock] fail_closed reason=classifier_error error_type={type(exc).__name__} status=503",
                    flush=True,
                )
                raise HTTPException(
                    status_code=503,
                    detail="Sensitivity classifier error; request failed closed with zero cloud egress.",
                )


proxy_handler_instance = SensitivityAirlock()
