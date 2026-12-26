"""Brace matching shared by the Rust inventories after their lexical masking."""

import re


def _block_end(text: str, start: int) -> int:
    """Return the offset after the matching brace, or EOF for an open block."""
    depth = 1
    while depth:
        end = text.find("}", start)
        if end == -1:
            return len(text)
        # Between closing braces the depth can only increase. Count the
        # intervening opens in one pass instead of visiting each byte in Python.
        depth += text.count("{", start, end) - 1
        start = end + 1
    return start


def mask_test_modules(text: str) -> str:
    marker = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*mod\s+\w+\s*\{")
    while match := marker.search(text):
        end = _block_end(text, match.end())
        text = text[: match.start()] + " " * (end - match.start()) + text[end:]
    return text


def function_spans(text: str) -> list[tuple[int, int, str]]:
    return [
        (match.start(), _block_end(text, match.end()), match.group(1))
        for match in re.finditer(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)[^;{]*\{", text, re.S)
    ]
