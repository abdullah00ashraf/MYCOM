"""Incremental, zero-sentence-buffering speech sanitizer for streaming LLM output."""

from __future__ import annotations

import re


class StreamingSpeechSanitizer:
    """Strips markdown, inline URLs, code blocks, and raw JSON incrementally per token chunk."""

    def __init__(self) -> None:
        self._carry = ""
        self._in_code_fence = False
        self._in_inline_code = False
        self._in_url = False
        self._brace_depth = 0
        self._at_line_start = True
        self._last_char_alnum = False
        self._emitted_json_placeholder = False
        self._emitted_code_placeholder = False

    def reset(self) -> None:
        self._carry = ""
        self._in_code_fence = False
        self._in_inline_code = False
        self._in_url = False
        self._brace_depth = 0
        self._at_line_start = True
        self._last_char_alnum = False
        self._emitted_json_placeholder = False
        self._emitted_code_placeholder = False

    def push(self, chunk: str) -> str:
        """Sanitizes `chunk` immediately without stalling completed words for full sentences."""
        if not chunk:
            return ""
        buf = self._carry + chunk
        self._carry = ""
        out: list[str] = []
        i = 0
        n = len(buf)

        while i < n:
            # Keep tiny tail lookahead only if buffer ends right inside a partial delimiter prefix
            rem = n - i
            if buf[i:] in ("`", "``", "*", "_", "~", "h", "ht", "htt", "http", "https", "https:", "http:", "https:/", "http:/"):
                self._carry = buf[i:]
                break

            # Track fenced code blocks ```...```
            if buf.startswith("```", i):
                self._in_code_fence = not self._in_code_fence
                if self._in_code_fence and not self._emitted_code_placeholder:
                    out.append(" code snippet on screen ")
                    self._emitted_code_placeholder = True
                elif not self._in_code_fence:
                    self._emitted_code_placeholder = False
                i += 3
                continue

            if self._in_code_fence:
                i += 1
                continue

            ch = buf[i]

            # Track JSON / raw dict blocks { ... }
            if ch == "{":
                if self._brace_depth == 0:
                    self._emitted_json_placeholder = False
                self._brace_depth += 1
                if not self._emitted_json_placeholder:
                    out.append(" structured details on screen ")
                    self._emitted_json_placeholder = True
                i += 1
                continue
            if ch == "}" and self._brace_depth > 0:
                self._brace_depth -= 1
                i += 1
                continue
            if self._brace_depth > 0:
                i += 1
                continue

            # Track URLs (http:// or https:// or markdown ](url))
            if buf.startswith("](", i):
                # Scan until closing ')' or wait for more input
                close_idx = buf.find(")", i + 2)
                if close_idx == -1:
                    self._carry = buf[i:]
                    break
                i = close_idx + 1
                continue

            if buf.startswith("https://", i) or buf.startswith("http://", i):
                self._in_url = True
                out.append(" link on screen ")
                i += 8 if buf.startswith("https://", i) else 7
                continue

            if self._in_url:
                if ch.isspace() or ch in "),;]}":
                    self._in_url = False
                    if ch.isspace():
                        out.append(" ")
                        self._at_line_start = ch == "\n"
                i += 1
                continue

            # Strip markdown headings / bullet markers at line start
            if self._at_line_start:
                if ch in "#>- \t":
                    if ch == "#" or (ch in ">-" and rem > 1 and buf[i + 1] == " "):
                        i += 1
                        continue
                    if ch == " ":
                        i += 1
                        continue
                self._at_line_start = False

            if ch == "\n":
                self._at_line_start = True
                out.append(" ")
                i += 1
                continue

            # Strip inline formatting characters (preserve snake_case underscores like node_a)
            if buf.startswith("**", i) or buf.startswith("__", i) or buf.startswith("~~", i):
                i += 2
                self._last_char_alnum = False
                continue
            if ch == "_":
                next_alnum = (i + 1 < n) and buf[i + 1].isalnum()
                if self._in_inline_code or (self._last_char_alnum and next_alnum):
                    out.append("_")
                    self._last_char_alnum = False
                i += 1
                continue
            if ch in "*`[]":
                if ch == "`":
                    self._in_inline_code = not self._in_inline_code
                i += 1
                self._last_char_alnum = False
                continue

            out.append(ch)
            self._last_char_alnum = ch.isalnum()
            i += 1

        joined = re.sub(r"[ \t]{2,}", " ", "".join(out))
        return joined

    def flush(self) -> str:
        """Flushes any trailing short holdback at end-of-stream."""
        rem = self._carry
        self._carry = ""
        if not rem or self._in_code_fence or self._brace_depth > 0 or self._in_url:
            return ""
        if rem in ("`", "``", "*", "**", "_", "__", "~", "~~", "#"):
            return ""
        return re.sub(r"[*`~_]", "", rem)


def sanitize_for_speech(text: str) -> str:
    """Stateless convenience helper returning speakable prose without markdown, URLs, or JSON."""
    sanitizer = StreamingSpeechSanitizer()
    body = sanitizer.push(text) + sanitizer.flush()
    return re.sub(r"\s+", " ", body).strip()
