"""Best-effort redaction for document excerpts."""
from __future__ import annotations

import collections
import re

ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")
REDACTIONS = [
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("openai-key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("anthropic-key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("hf-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("bearer", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*")),
    ("secret-assignment", re.compile(
        r"(?i)\b(?:password|passwd|passphrase|secret|api[_-]?key|access[_-]?token|private[_-]?key)"
        r"\b\s*[:=]\s*[\"']?([^\s\"']{8,})")),
]
URL_USERINFO = re.compile(r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)[^/@\s:]+:[^@\s]+@")
PRIVATE_IP = re.compile(r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2})\b")


def redact(text: str) -> tuple[str, collections.Counter[str]]:
    hits: collections.Counter[str] = collections.Counter()
    text = ANSI.sub("", text or "")
    text, n = URL_USERINFO.subn(r"\g<scheme><<REDACTED-URL-USERINFO>>@", text)
    hits["url-userinfo"] += n
    text, n = PRIVATE_IP.subn("<<REDACTED:private-ip>>", text)
    hits["private-ip"] += n
    for name, rx in REDACTIONS:
        text, n = rx.subn(f"<<REDACTED:{name}>>", text)
        hits[name] += n
    return text, hits
