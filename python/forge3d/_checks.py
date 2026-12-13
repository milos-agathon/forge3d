"""Common failure path for argument checks with fixed diagnostics."""

from __future__ import annotations


def reject_if(invalid: object, message: str, error: type[Exception] = ValueError) -> None:
    if invalid:
        raise error(message)
