"""Der Prüfzeitraum: gesucht wird davor, geöffnet wird er einmal.

Entschieden am 2026-12-22 (docs/FORSCHUNGSREGELN.md). Die Kursdaten enden am
2026-09-04 und wachsen nicht mehr; es kommt also nie wieder ein Zeitraum hinzu,
den noch niemand gesehen hat. Was ab ``holdout.start`` liegt, ist deshalb der
einzige ehrliche Prüfstein, den es noch gibt, und jede Suche, die hineinschaut,
verbraucht ihn.

Drei Arten von Läufen dürfen hinein:

* ``buy_and_hold``: die Messlatte. Dort wird nichts ausgewählt.
* ``smoke``: ein Testlauf prüft die Maschine. Er zählt nie als Beleg.
* die **Schlussprüfung**: ein Einzellauf mit festen Parametern, einmal je
  Strategie und Universum. Die Einmaligkeit setzt die Datenbank durch
  (``db/migrations/20261224_runs_schlusspruefung.sql``), nicht dieses Modul.

Dieses Modul ist rein: kein Datenbank-, Lake- oder Vault-Zugriff. API, Worker
und CLI rufen dieselbe Prüfung auf.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from quantrace.vault_layout import RESEARCH, coerce_purpose

GOVERNANCE = Path(__file__).resolve().parent.parent / "config/research_rules/governance.yaml"

#: Kaufen und Halten hat keine Parameter und keine Auswahl.
MESSLATTE = "buy_and_hold"

_GRAPH = "graph:"


class PruefzeitraumError(ValueError):
    """Der Lauf darf in diesem Zeitraum nicht rechnen. Der Text geht an Menschen."""


def familie(strategie: str) -> str:
    """Strategie ohne das Präfix der Graph-Specs; so zählt die Schlussprüfung."""
    s = str(strategie or "").strip()
    return s[len(_GRAPH) :] if s.startswith(_GRAPH) else s


def ist_messlatte(strategie: str) -> bool:
    """Nur die Strategie aus der Registry. Ein Graph gleichen Namens ist keine."""
    return str(strategie or "").strip() == MESSLATTE


def als_datum(wert: Any) -> date | None:
    """ISO-Text, ``date`` oder ``datetime`` zu ``date``. Unlesbares ist ``None``."""
    if isinstance(wert, datetime):
        return wert.date()
    if isinstance(wert, date):
        return wert
    try:
        return date.fromisoformat(str(wert or "").strip()[:10])
    except ValueError:
        return None


def beginn(pfad: Path | None = None) -> date:
    """Erster Tag des gesperrten Zeitraums aus ``governance.yaml``.

    Fehlt die Angabe, gibt es keinen stillen Ersatzwert: ohne Grenze wäre jede
    Suche erlaubt, und das merkte niemand.
    """
    pfad = pfad or GOVERNANCE
    try:
        roh = yaml.safe_load(pfad.read_text(encoding="utf-8")) or {}
    except OSError as e:
        raise PruefzeitraumError(f"Die Forschungsregeln sind nicht lesbar: {pfad.name}.") from e
    start = als_datum((roh.get("holdout") or {}).get("start"))
    if start is None:
        raise PruefzeitraumError(
            "In governance.yaml fehlt holdout.start. Ohne die Grenze des Prüfzeitraums "
            "startet kein Forschungslauf."
        )
    return start


def suchende(pfad: Path | None = None) -> date:
    """Letzter Tag, auf dem gesucht werden darf."""
    return beginn(pfad) - timedelta(days=1)


def beruehrt(ende: Any, pfad: Path | None = None) -> bool:
    """Hat ein Ergebnis mit diesem Enddatum den gesperrten Zeitraum gesehen?"""
    tag = als_datum(ende)
    return tag is not None and tag >= beginn(pfad)


def ende_von(ergebnis: Any) -> date | None:
    """Der letzte Tag, den ein Ergebnis-JSON gesehen hat, über alle drei Formen."""
    if not isinstance(ergebnis, dict):
        return None
    tage = [ergebnis.get("end"), (ergebnis.get("coverage") or {}).get("actual_end")]
    if isinstance(ergebnis.get("result"), dict):
        tage.append(ergebnis["result"].get("end"))
    tage += [f.get("test_end") for f in ergebnis.get("folds") or [] if isinstance(f, dict)]
    tage += [
        (r.get("result") or {}).get("end") for r in ergebnis.get("runs") or [] if isinstance(r, dict)
    ]
    return max((t for t in map(als_datum, tage) if t is not None), default=None)


def _de(tag: date) -> str:
    return tag.strftime("%d.%m.%Y")


def darf_alles(strategie: str, purpose: object) -> bool:
    """Testläufe und die Messlatte sind an keinen Zeitraum gebunden."""
    return coerce_purpose(purpose) != RESEARCH or ist_messlatte(strategie)


def mit_suchende(
    strategie: str, purpose: object, params: dict[str, Any] | None, pfad: Path | None = None
) -> dict[str, Any]:
    """``params`` mit dem Suchende als Ende, wenn keines genannt ist.

    Sonst füllte das Datenfenster des Lakes die Lücke, und jeder Forschungslauf
    ohne ausdrückliches Ende liefe in den gesperrten Zeitraum und würde abgelehnt.
    """
    p = dict(params or {})
    if not p.get("end") and not darf_alles(strategie, purpose):
        p["end"] = suchende(pfad).isoformat()
    return p


def pruefe(
    *,
    strategie: str,
    purpose: object,
    start: Any,
    ende: Any,
    schlusspruefung: bool = False,
    pfad: Path | None = None,
) -> None:
    """Darf dieser Lauf diesen Zeitraum rechnen? Wirft ``PruefzeitraumError``."""
    if schlusspruefung:
        grenze = beginn(pfad)
        if coerce_purpose(purpose) != RESEARCH or ist_messlatte(strategie):
            raise PruefzeitraumError(
                "Eine Schlussprüfung gibt es nur für eine Strategie in der Forschungsspur."
            )
        if als_datum(start) != grenze:
            raise PruefzeitraumError(f"Die Schlussprüfung beginnt am {_de(grenze)}.")
        ende_tag = als_datum(ende)
        if ende_tag is None or ende_tag <= grenze:
            raise PruefzeitraumError("Der Schlussprüfung fehlt ein gültiges Ende.")
        return
    if darf_alles(strategie, purpose):
        return
    grenze = beginn(pfad)
    bis = als_datum(ende)
    if bis is None:
        raise PruefzeitraumError(
            f"Dem Forschungslauf fehlt ein gültiges Ende. Gesucht wird bis {_de(suchende(pfad))}."
        )
    von = als_datum(start)
    if bis >= grenze or (von is not None and von >= grenze):
        raise PruefzeitraumError(
            f"Der Zeitraum ab {_de(grenze)} ist für die Schlussprüfung gesperrt. "
            f"Ein Forschungslauf darf höchstens bis {_de(suchende(pfad))} reichen, "
            f"dieser reicht bis {_de(bis)}."
        )
