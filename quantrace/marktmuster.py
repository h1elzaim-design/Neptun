"""Marktanteil und Eigenanteil eines Tages, und ob Verluste einem Muster folgen.

Der **Marktanteil** ist Beta mal Marktrendite. Beta kommt aus den 126
Handelstagen davor, nie aus dem Tag selbst. Der **Eigenanteil** ist der Rest.

Die Fragen an den Verlauf stehen fest (:data:`FRAGEN`) und nutzen nur, was am
Vorabend bekannt war. Es sind bewusst wenige: wer genug Umstände durchprobiert,
findet immer einen, unter dem eine Strategie verlor. Ein Muster gilt deshalb nur,
wenn es in beiden Hälften des Zeitraums in dieselbe Richtung zeigt, in keiner
davon nur knapp neben null liegt (:data:`T_JE_HAELFTE`) **und** über den ganzen
Zeitraum deutlich genug ist (:data:`T_GRENZE`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

BETA_TAGE = 126
#: Ein halbes Handelsjahr je Gruppe und Hälfte wäre schön; darunter ist es Zufall.
MINDEST_TAGE = 60
#: Vier Fragen zugleich: 1,96 wäre bei einer der vier zu oft Zufall (Bonferroni).
T_GRENZE = 2.5
#: Je Hälfte die Hälfte der Daten, also eine kleinere Hürde. Ganz ohne sie genügte
#: der zweiten Hälfte das richtige Vorzeichen bei einem Abstand nahe null.
T_JE_HAELFTE = 1.0
FRAGEN = ("markt_unruhig", "markt_schwach", "markt_fiel", "konto_im_rueckgang")


def rollendes_beta(r: np.ndarray, m: np.ndarray, fenster: int = BETA_TAGE) -> np.ndarray:
    """Beta je Tag aus den ``fenster`` Tagen davor.

    Für die ersten Tage gibt es kein Davor; dort gilt das Beta des ersten vollen
    Fensters. Schwankt der Markt nicht, ist Beta ``nan``.
    """
    s = pd.DataFrame({"r": r, "m": m})
    var = s["m"].rolling(fenster).var()
    beta = (s["r"].rolling(fenster).cov(s["m"]) / var.where(var > 1e-14)).shift(1)
    return beta.bfill(limit=fenster).to_numpy()


def _umstaende(markt: pd.Series, konto: pd.Series) -> pd.DataFrame:
    """Je Tag wahr oder falsch, aus Werten bis zum Vortag. ``nan``: noch nicht feststellbar."""
    m = markt.pct_change()
    kurz, lang = m.rolling(21).std(), m.rolling(252).std()
    mittel = markt.rolling(200).mean()
    monat = markt.pct_change(21)
    rueckgang = konto / konto.cummax() - 1.0
    am_markt = pd.DataFrame(
        {
            "markt_unruhig": (kurz > lang).where(lang.notna()),
            "markt_schwach": (markt < mittel).where(mittel.notna()),
            "markt_fiel": (monat < -0.05).where(monat.notna()),
        }
    ).shift(1)
    aus = am_markt.reindex(konto.index)
    aus["konto_im_rueckgang"] = (rueckgang < -0.10).shift(1)
    return aus[list(FRAGEN)]


@dataclass(frozen=True)
class Muster:
    """Eigenanteil an Tagen mit dem Umstand minus an den übrigen, aufs Jahr gerechnet."""

    id: str
    #: ``haelt`` | ``kippt`` | ``zu_schwach`` | ``zu_wenig_tage``
    befund: str
    n_tage: int
    unterschied: float | None = None
    erste_haelfte: float | None = None
    zweite_haelfte: float | None = None
    t: float | None = None

    def als_dict(self) -> dict[str, object]:
        return asdict(self)


def _unterschied(e: np.ndarray, ja: np.ndarray, jahr: float) -> float | None:
    if ja.sum() < MINDEST_TAGE or (~ja).sum() < MINDEST_TAGE:
        return None
    return float((e[ja].mean() - e[~ja].mean()) * jahr)


def _t(e: np.ndarray, ja: np.ndarray, jahr: float) -> float:
    """Newey-West: Tage mit hoher Schwankung kommen in Blöcken, nicht einzeln."""
    from quantrace.stats.attribution import factor_attribution

    return float(factor_attribution(e, ja.astype(float), ["umstand"], periods_per_year=jahr).exposures[0].t_stat)


def muster(markt: pd.Series, konto: pd.Series, eigen: pd.Series, *, jahr: float = 252.0) -> list[Muster]:
    """Die festen Fragen beantworten.

    ``markt`` ist der volle Verlauf der Messlatte und darf früher beginnen als das
    Konto. ``eigen`` ist der Eigenanteil je Tag auf dem Index des Kontos.
    """
    umstaende = _umstaende(markt, konto)
    aus = []
    for name in FRAGEN:
        gueltig = umstaende[name].notna() & eigen.notna()
        e = eigen[gueltig].to_numpy(dtype=float)
        ja = umstaende.loc[gueltig, name].to_numpy(dtype=bool)
        mitte = len(e) // 2
        eins, zwei = _unterschied(e[:mitte], ja[:mitte], jahr), _unterschied(e[mitte:], ja[mitte:], jahr)
        if eins is None or zwei is None:
            aus.append(Muster(name, "zu_wenig_tage", int(ja.sum())))
            continue
        t = _t(e, ja, jahr)
        deutlich = abs(t) >= T_GRENZE and all(
            abs(_t(e[h], ja[h], jahr)) >= T_JE_HAELFTE for h in (slice(None, mitte), slice(mitte, None))
        )
        befund = "kippt" if eins * zwei <= 0 else "haelt" if deutlich else "zu_schwach"
        aus.append(
            Muster(name, befund, int(ja.sum()), _unterschied(e, ja, jahr), eins, zwei, round(t, 2))
        )
    return aus


__all__ = ["BETA_TAGE", "FRAGEN", "MINDEST_TAGE", "T_GRENZE", "T_JE_HAELFTE", "Muster", "muster", "rollendes_beta"]
