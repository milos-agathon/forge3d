"""Share identical workflow parses across the preflight tests."""

from copy import deepcopy
from functools import lru_cache

import yaml


@lru_cache(maxsize=32)
def _parse_workflow(text: str):
    return yaml.load(text, Loader=yaml.BaseLoader)


def load_workflow(text: str) -> dict:
    # Callers reread the judged tree. Only identical text can reuse a parse,
    # and mutations of jobs or steps stay local to the caller.
    return deepcopy(_parse_workflow(text))
