"""Security, HS256 JWT session authentication, prompt isolation, and PII redaction."""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib.util
import json
import os
import re
import time
from typing import Any

HAS_PRESIDIO = importlib.util.find_spec("presidio_analyzer") is not None
_PRESIDIO_ANALYZER = None

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
_SECRET_RE = re.compile(
    r"\b(?:sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{12,}|ghp_[A-Za-z0-9]{16,}|AIzaSy[A-Za-z0-9_-]{20,})\b"
)
_UNTRUSTED_TAG_RE = re.compile(r"</?untrusted_caller_data>|<\|im_(?:start|end)\|>", re.IGNORECASE)


def _get_presidio():
    global _PRESIDIO_ANALYZER
    if not HAS_PRESIDIO:
        return None
    if _PRESIDIO_ANALYZER is None:
        from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]

        _PRESIDIO_ANALYZER = AnalyzerEngine()
    return _PRESIDIO_ANALYZER


def redact_pii(text: str) -> str:
    """Redacts emails, SSNs, phone numbers, card numbers, and bearer/API tokens."""
    if not text:
        return text

    redacted = _SECRET_RE.sub("[REDACTED_SECRET]", text)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    redacted = _SSN_RE.sub("[REDACTED_SSN]", redacted)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    redacted = _CARD_RE.sub("[REDACTED_CARD]", redacted)

    analyzer = _get_presidio()
    if analyzer is not None:
        results = sorted(
            analyzer.analyze(text=redacted, entities=["EMAIL_ADDRESS", "US_SSN", "PHONE_NUMBER", "CREDIT_CARD"], language="en"),
            key=lambda r: r.start,
            reverse=True,
        )
        for res in results:
            redacted = f"{redacted[:res.start]}[REDACTED_{res.entity_type}]{redacted[res.end:]}"

    return redacted


def redact_entities(entities: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in entities.items():
        if isinstance(v, str):
            out[k] = redact_pii(v)
        else:
            out[k] = v
    return out


def sanitize_untrusted_text(text: str) -> str:
    """Neutralizes prompt delimiter escapes inside untrusted spoken caller text."""
    return _UNTRUSTED_TAG_RE.sub("[FILTERED_TAG]", text).strip()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    pad = "=" * ((4 - (len(encoded) % 4)) % 4)
    return base64.urlsafe_b64decode(encoded + pad)


def issue_session_token(
    session_id: str,
    secret: str,
    ttl_sec: int = 900,
    subject: str = "caller",
) -> str:
    """Issues a compact HS256 JWT bound to `session_id` with explicit expiration (`exp`)."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": subject,
        "session_id": session_id,
        "iat": now,
        "exp": now + max(10, ttl_sec),
    }
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def verify_session_token(
    token: str | None,
    secret: str,
    expected_session_id: str | None = None,
) -> dict[str, Any]:
    """Verifies HS256 JWT signature, expiration, and optional session_id binding."""
    if not token or token.count(".") != 2:
        raise ValueError("Missing or malformed session token")

    h_b64, p_b64, s_b64 = token.split(".")
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    provided_sig = _b64url_decode(s_b64)
    if not hmac.compare_digest(expected_sig, provided_sig):
        raise ValueError("Invalid token signature")

    header = json.loads(_b64url_decode(h_b64))
    if header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm")

    claims = json.loads(_b64url_decode(p_b64))
    exp = claims.get("exp")
    if not isinstance(exp, (int, float)) or time.time() > float(exp):
        raise ValueError("Session token expired")

    if expected_session_id is not None and claims.get("session_id") != expected_session_id:
        raise ValueError("Token session_id mismatch")

    return claims


def get_runtime_env() -> str:
    """Resolves runtime environment; any non-development value on ENV or AGENT_ENV overrides dev."""
    env_val = os.getenv("ENV", "").strip().lower()
    agent_env_val = os.getenv("AGENT_ENV", "").strip().lower()
    for val in (env_val, agent_env_val):
        if val and val != "development":
            return val
    return env_val or agent_env_val or "development"


def is_development_env() -> bool:
    return get_runtime_env() == "development"


def parse_allowed_origins() -> list[str]:
    raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["http://localhost:3000"]


def validate_runtime_secrets(
    secret: str,
    api_key: str = "",
    livekit_url: str = "",
    allowed_origins: list[str] | None = None,
) -> None:
    """Fails fast outside ENV=development if insecure default keys/secrets, plaintext ws://, or wildcard CORS exist."""
    env = get_runtime_env()
    if env == "development":
        return

    if not api_key or api_key == "devkey":
        raise RuntimeError(f"Insecure LIVEKIT_API_KEY='{api_key}' forbidden in ENV={env}")
    if not secret or secret == "secret_replace_in_prod" or len(secret) < 16:
        raise RuntimeError(f"Insecure LIVEKIT_API_SECRET forbidden in ENV={env}")
    url_lower = (livekit_url or "").strip().lower()
    if not url_lower.startswith("wss://"):
        raise RuntimeError(f"Insecure plaintext LIVEKIT_URL='{livekit_url}' forbidden in ENV={env}; wss:// required")
    origins = allowed_origins if allowed_origins is not None else parse_allowed_origins()
    if any(o == "*" for o in origins):
        raise RuntimeError(f"Wildcard CORS '*' forbidden in ENV={env}")
