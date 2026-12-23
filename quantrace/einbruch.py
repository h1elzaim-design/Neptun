"""Woran ein Rückgang lag: Einbrüche finden, Tagesgewinne auf Aktien verteilen.

Eine **abgeleitete** Rechnung. Sie ruft die Engine auf und ändert nichts an ihr;
dieses Modul wird von keiner rechnenden Datei importiert und steht deshalb nicht
im Code-Stempel (``herkunft.rechnende_dateien``).

**Wie ein Tag zerlegt wird.** Zwischen gestern und heute ändert sich das Konto
nur aus zwei Gründen: die gestern gehaltenen Stücke haben einen neuen Kurs, und
heute wurde gehandelt. Gehandelt wird zum Schlusskurs plus Slippage, dazu
Gebühren. Also gilt exakt::

    Konto[t] − Konto[t−1] = Σ_i Stück[i, t−1] · (Kurs[i, t] − Kurs[i, t−1]) − Kosten[t]

Die Summe ist der Beitrag je Aktie, der Rest sind Kosten. Beides wird in Geld
aufaddiert und durch den Kontostand am Hoch geteilt. Damit ergeben die Beiträge
eines Einbruchs zusammen genau seine Tiefe, ohne Restposten.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from quantrace.models import BacktestConfig, MarketData, StrategySpec

#: Hochzählen, wenn sich die Ausgabe ändert: alte Ergebnisse im Lake gelten dann nicht mehr.
FASSUNG = 1

#: So viele Einbrüche nennt der Bericht, und ab dieser Tiefe.
ANZAHL = 8
MINDESTENS = 0.05
#: Zeitpunkte je Einbruch, an denen die Beiträge abgelegt werden.
SCHRITTE = 40
#: Je Zeitpunkt bleiben die größten Verlierer und Gewinner; der Rest wird summiert.
VERLIERER, GEWINNER = 8, 3
#: Spalten je Block. Ein Block über 5.500 Tage sind rund 11 MiB je Feld.
_BLOCK = 256
#: Reststücke unter dieser Größe sind Rundung, keine Position.
_STAUB = 1e-9


# ---------------------------------------------------------------------------
# Einbrüche
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Einbruch:
    """Indizes in die Tagesreihe. ``erholt`` ist ``None``, solange das Hoch fehlt."""

    beginn: int
    tief: int
    erholt: int | None
    tiefe: float


def einbrueche(
    konto: Sequence[float] | np.ndarray, *, anzahl: int = ANZAHL, mindestens: float = MINDESTENS
) -> list[Einbruch]:
    """Die tiefsten Rückgänge, tiefster zuerst, ohne Überschneidung von Hoch bis Tief.

    Ein Einbruch läuft vom Hoch zum Tief. Fällt das Konto auf dem Weg zurück
    erneut, ist das ein eigener Einbruch ab dem Zwischenhoch: sonst verschluckte
    ein Rückgang ab 2000, der erst 2013 aufgeholt ist, das ganze Jahr 2008.
    """
    v = np.asarray(konto, dtype=float)
    aus: list[Einbruch] = []
    offen = [(0, len(v))]
    while offen:
        lo, hi = offen.pop()
        hoch = lo
        while hoch < hi - 1:
            if v[hoch + 1] >= v[hoch]:
                hoch += 1
                continue
            wieder = np.flatnonzero(v[hoch + 1 : hi] >= v[hoch])
            erholt = hoch + 1 + int(wieder[0]) if wieder.size else None
            grenze = hi if erholt is None else erholt
            tief = hoch + 1 + int(np.argmin(v[hoch + 1 : grenze]))
            tiefe = float(v[tief] / v[hoch] - 1.0)
            if tiefe <= -mindestens:
                aus.append(Einbruch(hoch, tief, erholt, tiefe))
                offen.append((tief, grenze))
            if erholt is None:
                break
            hoch = erholt
    return sorted(aus, key=lambda e: e.tiefe)[:anzahl]


# ---------------------------------------------------------------------------
# Die Engine laufen lassen und ihr Portfolio behalten
# ---------------------------------------------------------------------------
class _Mitschnitt:
    """Steht für ``vectorbt`` und merkt sich das Portfolio, das die Engine baut.

    Die Engine gibt nur Kennzahlen zurück und wirft das Portfolio weg. Ihren
    Ablauf hier nachzubauen hieße, ihn zweimal zu pflegen; sie bekommt vectorbt
    aber als Argument, und an dieser Stelle lässt sich mitlesen.
    """

    def __init__(self, vbt: Any) -> None:
        self._vbt = vbt
        self.portfolio: Any = None

    @property
    def Portfolio(self) -> _Mitschnitt:  # noqa: N802 — heißt in vectorbt so
        return self

    def from_orders(self, *args: Any, **kwargs: Any) -> Any:
        self.portfolio = self._vbt.Portfolio.from_orders(*args, **kwargs)
        return self.portfolio

    def from_signals(self, *args: Any, **kwargs: Any) -> Any:
        self.portfolio = self._vbt.Portfolio.from_signals(*args, **kwargs)
        return self.portfolio


@dataclass
class Abschnitt:
    """Ein gerechneter Zeitraum. Ein Walk-Forward besteht aus mehreren."""

    tage: pd.DatetimeIndex
    symbole: list[str]
    konto: np.ndarray
    kurs: np.ndarray
    #: Aufträge: Tag, Spalte, Stück mit Vorzeichen, Preis, Gebühr.
    tag: np.ndarray
    spalte: np.ndarray
    stueck: np.ndarray
    preis: np.ndarray
    gebuehr: np.ndarray
    #: 1 bei einem gemeinsamen Konto, 1/n bei getrennten.
    gewicht: float = 1.0


def rechne_abschnitt(spec: StrategySpec, data: MarketData, config: BacktestConfig) -> Abschnitt:
    """Einen Backtest genau so rechnen wie der Lauf, aber mit Aufträgen und Kursen."""
    import vectorbt as vbt

    from quantrace.backtest_runner import _execute_inner, _ohne_vbt_cache
    from quantrace.strategy import load_strategy

    mit = _Mitschnitt(vbt)
    with _ohne_vbt_cache(vbt):
        ergebnis = _execute_inner(mit, load_strategy(spec), spec.strategy_id, data, config)
        pf = mit.portfolio
        konto = ergebnis.equity_curve
        kurs = pf.close
        if isinstance(kurs, pd.Series):
            kurs = kurs.to_frame()
        auftraege = pf.orders.records
        getrennt = config.capital_model == "independent"
    kauf = np.where(auftraege["side"].to_numpy() == 0, 1.0, -1.0)
    return Abschnitt(
        tage=pd.DatetimeIndex(konto.index),
        symbole=[str(s) for s in kurs.columns],
        konto=konto.to_numpy(dtype=float),
        kurs=kurs.to_numpy(dtype=float),
        tag=auftraege["idx"].to_numpy(dtype=np.int64),
        spalte=auftraege["col"].to_numpy(dtype=np.int64),
        stueck=auftraege["size"].to_numpy(dtype=float) * kauf,
        preis=auftraege["price"].to_numpy(dtype=float),
        gebuehr=auftraege["fees"].to_numpy(dtype=float),
        gewicht=1.0 / kurs.shape[1] if getrennt else 1.0,
    )


# ---------------------------------------------------------------------------
# Verteilen
# ---------------------------------------------------------------------------
@dataclass
class Verlauf:
    """Mehrere Abschnitte als ein Konto, wie ``walk_forward`` sie aneinanderreiht.

    Jeder Abschnitt startet dort, wo der vorige endete. Am ersten Tag eines
    Abschnitts steht die Kurve deshalb still; die Kosten des ersten Kaufs liegen
    davor und gehören zu keiner Tagesrendite.
    """

    abschnitte: list[Abschnitt]
    tage: pd.DatetimeIndex = field(init=False)
    konto: np.ndarray = field(init=False)
    symbole: list[str] = field(init=False)
    faktoren: list[float] = field(init=False)

    def __post_init__(self) -> None:
        stand, teile, self.faktoren = 1.0, [], []
        for a in self.abschnitte:
            f = stand / a.konto[0]
            self.faktoren.append(f)
            teile.append(a.konto * f)
            stand = float(teile[-1][-1])
        self.konto = np.concatenate(teile)
        self.tage = pd.DatetimeIndex(np.concatenate([a.tage.to_numpy() for a in self.abschnitte]))
        self.symbole = sorted({s for a in self.abschnitte for s in a.symbole})

    def kosten(self) -> np.ndarray:
        """Slippage, Spread und Gebühren je Tag, im Maßstab von ``konto``."""
        teile = []
        for a, f in zip(self.abschnitte, self.faktoren, strict=True):
            k = np.zeros(len(a.tage))
            np.add.at(k, a.tag, a.stueck * (a.preis - a.kurs[a.tag, a.spalte]) + a.gebuehr)
            k[0] = 0.0
            teile.append(k * a.gewicht * f)
        return np.concatenate(teile)

    def bloecke(self):
        """Je Block von Aktien: Spalten in ``symbole``, Gewinn und Wert je Tag.

        Blockweise, weil ein volles Feld über 2.000 Papiere und 22 Jahre rund
        90 MiB belegt und hier drei davon gleichzeitig nötig wären.
        """
        ort = {s: i for i, s in enumerate(self.symbole)}
        ab = 0
        for a, f in zip(self.abschnitte, self.faktoren, strict=True):
            n = len(a.tage)
            for von in range(0, len(a.symbole), _BLOCK):
                bis = min(von + _BLOCK, len(a.symbole))
                hier = (a.spalte >= von) & (a.spalte < bis)
                if hier.any():
                    stueck = np.zeros((n, bis - von))
                    np.add.at(stueck, (a.tag[hier], a.spalte[hier] - von), a.stueck[hier])
                    stueck = np.cumsum(stueck, axis=0)
                    stueck[np.abs(stueck) < _STAUB] = 0.0
                    kurs = a.kurs[:, von:bis]
                    # Vor dem ersten Kurs steht NaN, dort gibt es auch keine Stücke.
                    wert = np.where(stueck != 0.0, stueck * kurs, 0.0)
                    gewinn = np.zeros_like(wert)
                    gewinn[1:] = np.where(stueck[:-1] != 0.0, stueck[:-1] * np.diff(kurs, axis=0), 0.0)
                    spalten = np.array([ort[s] for s in a.symbole[von:bis]])
                    skala = a.gewicht * f
                    yield slice(ab, ab + n), spalten, gewinn * skala, wert * skala
            ab += n


def _schritte(e: Einbruch) -> np.ndarray:
    return np.unique(np.linspace(e.beginn, e.tief, min(SCHRITTE, e.tief - e.beginn + 1)).round().astype(int))


def beitraege(v: Verlauf, fenster: Sequence[Einbruch]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Je Einbruch: aufgelaufener Beitrag (Schritt × Aktie) und Gewicht am Hoch.

    Einheit ist der Anteil am Kontostand des Hochs.
    """
    schritte = [_schritte(e) for e in fenster]
    pfade = [np.zeros((len(s), len(v.symbole))) for s in schritte]
    gewichte = [np.zeros(len(v.symbole)) for _ in fenster]
    for zeilen, spalten, gewinn, wert in v.bloecke():
        # Beginnt der Einbruch vor diesem Abschnitt, zählen hier alle Tage bis zum Schritt.
        summe = np.vstack([np.zeros(gewinn.shape[1]), np.cumsum(gewinn, axis=0)])
        n = zeilen.stop - zeilen.start
        for e, s, pfad, gewicht in zip(fenster, schritte, pfade, gewichte, strict=True):
            bis = np.clip(s + 1 - zeilen.start, 0, n)
            von = int(np.clip(e.beginn + 1 - zeilen.start, 0, n))
            pfad[:, spalten] += (summe[np.maximum(bis, von)] - summe[von]) / v.konto[e.beginn]
            if zeilen.start <= e.beginn < zeilen.stop:
                gewicht[spalten] += wert[e.beginn - zeilen.start] / v.konto[e.beginn]
    return pfade, gewichte


def _iso(t: Any) -> str:
    return pd.Timestamp(t).date().isoformat()


def _rund(x: np.ndarray, stellen: int = 5) -> list[float]:
    return [float(w) + 0.0 for w in np.round(x, stellen)]


def _auswahl(pfad: np.ndarray) -> np.ndarray:
    """Wer an irgendeinem Zeitpunkt zu den größten Verlierern oder Gewinnern zählte."""
    drin: set[int] = set()
    for zeile in pfad:
        folge = np.argsort(zeile, kind="stable")
        drin.update(int(i) for i in folge[:VERLIERER] if zeile[i] < 0)
        drin.update(int(i) for i in folge[-GEWINNER:] if zeile[i] > 0)
    return np.array(sorted(drin, key=lambda i: pfad[-1, i]), dtype=int)


def zusammenfassen(v: Verlauf, *, bis: str | None = None) -> dict[str, Any]:
    """Das Ergebnis für den Bericht, klein genug für ein JSON.

    ``bis`` schneidet am letzten sichtbaren Tag ab: was eine Strategie im
    Prüfzeitraum tat, wird hier gar nicht erst ausgewertet.
    """
    n = len(v.tage) if bis is None else int(v.tage.searchsorted(pd.Timestamp(bis), side="right"))
    if n < 2:
        raise ValueError("Im sichtbaren Zeitraum gibt es keine zwei Handelstage.")
    konto, tage = v.konto[:n], v.tage[:n]
    kosten = v.kosten()[:n]
    summe_kosten = np.cumsum(kosten)
    fenster = einbrueche(konto)
    pfade, gewichte = beitraege(v, fenster)

    aus = []
    for e, pfad, gewicht in zip(fenster, pfade, gewichte, strict=True):
        s = _schritte(e)
        k = -(summe_kosten[s] - summe_kosten[e.beginn]) / konto[e.beginn]
        ende = pfad[-1]
        wahl = _auswahl(pfad)
        rest = pfad.sum(axis=1) - pfad[:, wahl].sum(axis=1)
        verluste = np.sort(ende[ende < 0])
        haelfte = int(np.searchsorted(-np.cumsum(verluste), -verluste.sum() / 2)) + 1
        aus.append(
            {
                "beginn": _iso(tage[e.beginn]),
                "tief": _iso(tage[e.tief]),
                "erholt": None if e.erholt is None else _iso(tage[e.erholt]),
                "tiefe": round(e.tiefe, 6),
                "schritte": [_iso(tage[i]) for i in s],
                "aktien": [
                    {
                        "symbol": v.symbole[i],
                        "gewicht_am_hoch": round(float(gewicht[i]), 5),
                        "pfad": _rund(pfad[:, i]),
                    }
                    for i in wahl
                ],
                "uebrige": {
                    "anzahl": int(np.count_nonzero(ende)) - int(np.count_nonzero(ende[wahl])),
                    "pfad": _rund(rest),
                },
                "kosten": _rund(k),
                "n_gehalten": int(np.count_nonzero(np.any(pfad != 0, axis=0))),
                "n_verlierer": int(verluste.size),
                "haelfte_durch": haelfte if verluste.size else 0,
                "am_hoch_gehalten": int(np.count_nonzero(gewicht)),
                "am_hoch_investiert": round(float(gewicht.sum()), 4),
            }
        )
    return {
        "fassung": FASSUNG,
        "von": _iso(tage[0]),
        "bis": _iso(tage[-1]),
        "konto": [float(f"{x:.8g}") for x in konto / konto[0]],
        "einbrueche": aus,
        "kosten_je_jahr": _kosten_je_jahr(tage, konto, kosten),
    }


def _kosten_je_jahr(tage: pd.DatetimeIndex, konto: np.ndarray, kosten: np.ndarray) -> list[dict[str, Any]]:
    """Summe der Tageskosten, jede am Kontostand des Vortags gemessen."""
    anteil = pd.Series(np.r_[0.0, kosten[1:] / konto[:-1]], index=tage)
    return [
        {"jahr": int(j), "anteil": round(float(x), 5)} for j, x in anteil.groupby(tage.year).sum().items()
    ]


# ---------------------------------------------------------------------------
# Gegen das gespeicherte Ergebnis halten
# ---------------------------------------------------------------------------
#: Dieselbe Rechnung auf anderer Hardware weicht in der letzten Stelle ab, nicht in der sechsten.
TOLERANZ = 1e-5


def abweichung(gespeichert: Sequence[float], nachgerechnet: Sequence[float]) -> float | None:
    """Größter relativer Abstand beider Verläufe; ``None``, wenn die Tage nicht passen."""
    a, b = np.asarray(gespeichert, dtype=float), np.asarray(nachgerechnet, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        return None
    return float(np.max(np.abs((a / a[0]) / (b / b[0]) - 1.0)))


__all__ = [
    "FASSUNG",
    "TOLERANZ",
    "Abschnitt",
    "Einbruch",
    "Verlauf",
    "abweichung",
    "beitraege",
    "einbrueche",
    "rechne_abschnitt",
    "zusammenfassen",
]
