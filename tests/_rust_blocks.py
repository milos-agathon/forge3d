"""Mask Rust source and find blocks without moving source offsets."""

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


def production_text(text: str, *, rust_lifetimes: bool = False) -> str:
    """Mask comments, literals and test modules for the source inventories."""
    # Historical conversion ledgers use the original quote rule. Opt a file
    # into the Rust character rule only after comparing its ordered inventory.
    char_literal = (
        r"'(?:[^'\\\r\n]|\\(?:x[0-9A-Fa-f]{2}|u\{[0-9A-Fa-f_]+\}|.))'"
        if rust_lifetimes else r"'(?:\\.|[^'\\])*'"
    )
    pattern = re.compile(
        r"//[^\n]*|/\*.*?\*/|r#*\".*?\"#*|\"(?:\\.|[^\"\\])*\"|" + char_literal,
        re.S,
    )
    text = pattern.sub(lambda match: " " * len(match.group(0)), text)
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
