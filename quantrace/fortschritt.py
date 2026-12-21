"""Wo steht ein Lauf gerade — Schritt, Stand, ungefähre Restzeit.

Bis hierher sah man an einem rechnenden Lauf genau eins: ``running``. Ein
Sweep über 2.054 Papiere läuft eine Stunde, und ob er in Minute 50 beim
Laden hängt oder bei Kombination 5 von 6 steht, war nicht zu unterscheiden.

**Wie es reist.** Die Rechnung läuft als CLI-Unterprozess (Worker und
``run-local``). Sie schreibt ihren Stand als kleine JSON-Datei nach
``QUANTRACE_PROGRESS_FILE``; der Elternprozess liest sie und schickt sie mit
seinem Lebenszeichen an die API. Ohne die Variable tut dieses Modul nichts —
Tests, Notebooks und CLI-Aufrufe von Hand bleiben, wie sie sind.

**Die Restzeit ist eine Schätzung, und sie sagt das.** Gerechnet wird aus der
bisherigen Zeit je Einheit (Block, Kombination) — ein Mittel über alles
Bisherige, kein gleitendes Fenster, damit die Zahl nicht bei jeder schnellen
oder langsamen Kombination springt. Bei parallelen Workern zählen Wellen
statt Einheiten: vier Worker, sechs Kombinationen, vier fertig heisst „noch
eine Welle", nicht „noch die Hälfte der bisherigen Zeit". Vor der ersten
fertigen Einheit gibt es keine Schätzung, statt einer geratenen.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any

#: Die Schritte eines Laufs in ihrer Reihenfolge. ``starten`` schreibt der
#: Worker selbst, bevor die CLI läuft (Klonen, Python-Start, Imports);
#: ``speichern`` ebenso, danach (Note rendern, Commit, Push).
STUFEN: dict[str, str] = {
    "starten": "Starten",
    "laden": "Daten laden",
    "rechnen": "Rechnen",
    "bewerten": "Bewerten",
    "speichern": "Speichern",
}

ENV = "QUANTRACE_PROGRESS_FILE"

#: Höchstens so oft wird geschrieben, ausser ein Schritt wechselt oder endet.
#: Die Datei liest ohnehin nur alle paar Sekunden jemand.
_MIN_ABSTAND_S = 1.0

_zustand: dict[str, Any] = {}
_zuletzt_geschrieben = 0.0


def _ziel() -> Path | None:
    roh = os.environ.get(ENV, "").strip()
    return Path(roh) if roh else None


def aktiv() -> bool:
    return _ziel() is not None


def restzeit(
    vergangen_s: float, done: int, total: int | None, parallel: int = 1
) -> float | None:
    """Geschätzte Restzeit des Schritts — oder ``None``, solange nichts fertig ist.

    ``parallel`` > 1 rechnet in Wellen: ``p`` Einheiten starten zusammen und
    werden etwa zusammen fertig. Die Dauer einer Welle ist die Zeit bisher
    durch die angebrochenen Wellen; offen ist, was von allen Wellen noch fehlt.
    Die erste fertige Kombination von sechs auf vier Prozessen heisst also
    „etwa eine Welle und drei Viertel", nicht „fünfmal so lange wie bisher".
    """
    if not total or done <= 0 or vergangen_s < 0:
        return None
    rest = max(0, total - done)
    if rest == 0:
        return 0.0
    p = max(1, min(int(parallel), int(total)))
    if p == 1:
        return vergangen_s / done * rest
    welle_s = vergangen_s / math.ceil(done / p)
    wellen_offen = math.ceil(total / p) - done / p
    return welle_s * max(0.0, wellen_offen)


def _schreiben(erzwingen: bool = False) -> None:
    global _zuletzt_geschrieben
    ziel = _ziel()
    if ziel is None:
        return
    jetzt = time.time()
    if not erzwingen and jetzt - _zuletzt_geschrieben < _MIN_ABSTAND_S:
        return
    daten = dict(_zustand)
    daten["aktualisiert"] = jetzt
    daten["eta_s"] = restzeit(
        jetzt - float(daten.get("stufe_seit") or jetzt),
        int(daten.get("done") or 0),
        daten.get("total"),
        int(daten.get("parallel") or 1),
    )
    try:
        ziel.parent.mkdir(parents=True, exist_ok=True)
        # Atomar: der Leser sieht die alte oder die neue Datei, nie eine halbe.
        fd, tmp = tempfile.mkstemp(dir=str(ziel.parent), prefix=".fortschritt-")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(daten, fh)
        os.replace(tmp, ziel)
        _zuletzt_geschrieben = jetzt
    except OSError:
        # Eine Anzeige darf keinen Lauf kosten.
        pass


def stufe(
    name: str,
    *,
    total: int | None = None,
    einheit: str | None = None,
    parallel: int = 1,
    detail: str | None = None,
) -> None:
    """Einen neuen Schritt beginnen. ``total`` in ``einheit`` (Papiere, Kombinationen)."""
    ziel = _ziel()
    if ziel is None:
        return
    if not _zustand:
        # Der Worker hat vor der CLI schon ``starten`` geschrieben — dessen
        # Startzeit und Dauer gehören zur Geschichte dieses Laufs.
        alt = lesen(ziel) or {}
        for feld in ("gestartet", "stufen_dauer", "stufe", "stufe_seit"):
            if feld in alt:
                _zustand[feld] = alt[feld]
    jetzt = time.time()
    dauer = dict(_zustand.get("stufen_dauer") or {})
    vorige = _zustand.get("stufe")
    if vorige and vorige != name and _zustand.get("stufe_seit"):
        dauer[vorige] = round(jetzt - float(_zustand["stufe_seit"]), 1)
    _zustand.update(
        stufe=name,
        label=STUFEN.get(name, name),
        total=total,
        done=0,
        einheit=einheit,
        parallel=max(1, int(parallel)),
        detail=detail,
        stufe_seit=jetzt,
        stufen_dauer=dauer,
    )
    _zustand.setdefault("gestartet", jetzt)
    _schreiben(erzwingen=True)


def stand(done: int, *, detail: str | None = None) -> None:
    """``done`` Einheiten des laufenden Schritts sind fertig."""
    if not aktiv() or not _zustand:
        return
    _zustand["done"] = int(done)
    if detail is not None:
        _zustand["detail"] = detail
    fertig = _zustand.get("total") is not None and done >= int(_zustand["total"])
    _schreiben(erzwingen=fertig)


def weiter(n: int = 1, *, detail: str | None = None) -> None:
    """Eine (oder ``n``) weitere Einheit fertig."""
    if not aktiv() or not _zustand:
        return
    stand(int(_zustand.get("done") or 0) + n, detail=detail)


def zuruecksetzen() -> None:
    """Für Tests: Zustand dieses Prozesses vergessen."""
    global _zuletzt_geschrieben
    _zustand.clear()
    _zuletzt_geschrieben = 0.0


def lesen(pfad: Path | str) -> dict[str, Any] | None:
    """Die Datei lesen — ``None``, wenn sie (noch) fehlt oder kaputt ist."""
    try:
        with open(pfad, encoding="utf-8") as fh:
            daten = json.load(fh)
    except (OSError, ValueError):
        return None
    return daten if isinstance(daten, dict) else None


def schreiben_fuer(pfad: Path | str, name: str, **felder: Any) -> None:
    """Den Stand **von aussen** setzen — für den Worker vor und nach der CLI.

    Übernimmt ``gestartet`` und die Dauer der bisherigen Schritte aus der
    Datei, damit ``speichern`` die Geschichte der CLI nicht überschreibt.
    """
    alt = lesen(pfad) or {}
    jetzt = time.time()
    dauer = dict(alt.get("stufen_dauer") or {})
    if alt.get("stufe") and alt.get("stufe") != name and alt.get("stufe_seit"):
        dauer[alt["stufe"]] = round(jetzt - float(alt["stufe_seit"]), 1)
    daten = {
        "stufe": name,
        "label": STUFEN.get(name, name),
        "total": None,
        "done": 0,
        "einheit": None,
        "parallel": 1,
        "detail": None,
        "stufe_seit": jetzt,
        "gestartet": alt.get("gestartet", jetzt),
        "stufen_dauer": dauer,
        "aktualisiert": jetzt,
        "eta_s": None,
        **felder,
    }
    ziel = Path(pfad)
    try:
        ziel.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(ziel.parent), prefix=".fortschritt-")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(daten, fh)
        os.replace(tmp, ziel)
    except OSError:
        pass
