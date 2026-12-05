from __future__ import annotations

import re

from .skills import ALIASES

_TOK = re.compile(r"[a-z0-9][a-z0-9+#.]*[a-z0-9+#]|[a-z0-9]")
STOP = set(
    "a an the and or of to in for with on at by from as is are be we you our your will this that "
    "it its their they them who what role team work working looking experience years year plus "
    "strong good great join help build building across using use new".split()
)


def tokenize(text: str) -> list[str]:
    toks = [t.rstrip(".") for t in _TOK.findall(text.lower())]
    return [ALIASES.get(t, t) if " " not in ALIASES.get(t, t) else t for t in toks if t not in STOP]
