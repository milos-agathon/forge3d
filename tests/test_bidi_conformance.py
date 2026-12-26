from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load_table_generator_module():
    path = ROOT / "src" / "labels" / "shape" / "generate_unicode_tables.py"
    spec = importlib.util.spec_from_file_location("generate_unicode_tables", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bidi_conformance() -> None:
    """Pin the exact inputs used by the Rust bidi_conformance_corpus test."""
    directory = ROOT / "tests" / "data" / "unicode"
    # Normalize checkout line endings before checking the vendored data.
    expected = {
        "BidiCharacterTest.txt": "c098a3ec4fa9c321bd7e6251bcdec8f95de1aed88041f1dba4fd00d0e8a4c6f9",
        "BidiTest.txt": "72bcf937b7b4287b6e5e3f63186c8c414f8f180b548952575ac64b3074d70d14",
    }
    for name, digest in expected.items():
        actual = hashlib.sha256()
        with (directory / name).open(encoding="utf-8") as source:
            while block := source.read(64 * 1024):
                actual.update(block.encode("utf-8"))
        assert actual.hexdigest() == digest, name


@pytest.mark.parametrize("corrupted_name", ["BidiBrackets.txt", "emoji-data.txt"])
def test_table_generator_rejects_each_corrupted_unicode_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupted_name: str
) -> None:
    generator = _load_table_generator_module()
    brackets = tmp_path / "BidiBrackets.txt"
    emoji = tmp_path / "emoji-data.txt"
    brackets.write_bytes(b"valid brackets")
    emoji.write_bytes(b"valid emoji")
    monkeypatch.setattr(
        generator,
        "SOURCE_HASHES",
        {
            brackets.name: hashlib.sha256(brackets.read_bytes()).hexdigest(),
            emoji.name: hashlib.sha256(emoji.read_bytes()).hexdigest(),
        },
    )
    (brackets if corrupted_name == brackets.name else emoji).write_bytes(b"corrupted")
    with pytest.raises(ValueError, match=rf"SHA-256 mismatch for {corrupted_name}"):
        generator.verify_sources(brackets, emoji)
