"""Name und Kopf einer Ergebnisdatei, für alle, die eine schreiben.

Die Versuchszählung (``api/services/versuche.py``) liest die Dateien unter
``backtests/``. Universum, Spur und Strategie standen bis zum 2026-12-22 nur in
der Vault-Note daneben; ein lokal gerechneter Lauf ohne Note war damit unsichtbar.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date
from typing import Any

from quantrace.vault_layout import RESEARCH, coerce_purpose


def kopf(strategie: str, universum: str, purpose: object) -> dict[str, str]:
    """Felder, die jedes Ergebnis über sich selbst sagt."""
    return {"strategy": strategie, "universe": universum, "purpose": coerce_purpose(purpose)}


def name(
    stamm: str,
    universum: str,
    start: date,
    ende: date,
    purpose: object,
    param_space: dict[str, Any] | None = None,
) -> str:
    """Dateiname mit Suchfeld und Spur.

    Zwei Sweeps mit verschiedenen Werten im selben Zeitraum überschrieben sich
    sonst, und die Versuche des ersten verschwänden aus der Zählung. Ein
    Testlauf heißt anders, damit er nie ein Forschungsergebnis ersetzt.
    """
    teile = [stamm, universum, start.isoformat(), ende.isoformat()]
    if param_space is not None:
        text = json.dumps(param_space, sort_keys=True, default=str)
        teile.append(hashlib.sha256(text.encode()).hexdigest()[:8])
    if coerce_purpose(purpose) != RESEARCH:
        teile.append("smoke")
    return "__".join(teile) + ".json"
