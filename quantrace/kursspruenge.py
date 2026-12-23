"""Kurssprünge, die nie stattgefunden haben.

Gemessen am 2026-12-22 auf ``us_top500_liquid_v3``: an 111 Tagen, an denen ein
Papier handelbar war, zeigte unsere bereinigte Reihe einen Sprung, den die
bereinigte Spalte des Anbieters nicht hat. Kaufen und Halten stand dadurch bis
2021 bei Sharpe 0,41 statt 0,39. Der Abstand, an dem jede Strategie gemessen
wird, bestand zum guten Teil aus Datenfehlern.

Drei Regeln, jede am Rohkurs ablesbar:

``split_nicht_im_kurs``
    Der Feed nennt einen Split, der Rohkurs läuft an dem Tag glatt durch
    (``PIXR`` 2005-04-19, ``BRCD`` 2007-06-27). Er war dort schon umgerechnet,
    und wer noch einmal teilt, erfindet +100 %. Halbiert sich der Kurs wenige
    Tage davor oder danach, gehört der Split dorthin. Sonst entfällt er.
``aktion_fehlt``
    Der Rohkurs springt ohne Aktion im Feed, die Anbieterspalte läuft glatt und
    bleibt auf dem neuen Verhältnis (``HON`` 2002-10-15, ``MT`` 2009-08-05).
    Übernommen wird die Rendite des Anbieters.
fremde Zeilen
    Fast kein Umsatz auf ganz anderem Kurs (``UCG`` 2010-12-31: zehn Stück zum
    Vierfachen), oder eine einzelne Zeile beim Dreifachen und zurück (``NLG``
    2015-06-12). Sie werden zur Lücke.

**Warum die Automatik das darf, obwohl sie nicht weiß, was es war.** Ob ein
Bruch ein Einheitenfehler oder ein fehlender Split ist, bleibt offen
(``data/corrections/README.md``). Für die *Rendite* ist es gleich: in beiden
Fällen hat niemand an dem Tag die Hälfte verloren. Und jede Regel hier macht die
Bewegung eines Tages kleiner, nie größer. Einen Sprung wie die +303 % in
``CTAS`` kann sie nicht erzeugen.

**Ausschüttungen** stehen im Feed je *heutiger* Aktie, der Rohkurs je damaliger.
``dividenden_je_damaliger_aktie`` rechnet sie zurück.

**Was sie nicht kann.** Tragen beide Spalten denselben Bruch, sieht ein
Datenfehler aus wie ein Absturz. Das entscheidet ein Mensch mit ``was: niveau``.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field

import numpy as np

SPLIT_NICHT_IM_KURS = "split_nicht_im_kurs"
AKTION_FEHLT = "aktion_fehlt"

#: Kleinere Splits gehen im Tagesrauschen unter: ein Kurs, der 25 % steigt,
#: widerlegt keinen 5:4-Split.
KLEINSTER_SPLIT = float(np.log(1.4))
#: So viel kleiner muss die Bewegung werden, damit eingegriffen wird.
MINDESTGEWINN = 0.2
#: Ab diesem Anteil am Vortageskurs erklärt die Ausschüttung den Rückgang.
SONDERAUSSCHUETTUNG = 0.1
#: Unter dieser Quote rundet die Anbieterspalte zu grob, um etwas zu bezeugen.
ZEUGE_AB = 0.0012
#: So nah (im Logarithmus) muss eine Zahl am Anbieter liegen, um gestützt zu sein.
ZEUGE_NAH = 0.3
#: Ab hier gelten Rohkurs und Verhältnis der Spalten als gebrochen.
BRUCH = float(np.log(1.3))
#: Das neue Verhältnis muss die nächsten Zeilen halten. Sonst steht die
#: Anbieterspalte still, während der Kurs wirklich fällt.
#: Bis hierher ist ein Ausschlag der Faktorkurve eine Handvoll kaputter Zeilen.
#: Unter den v3-Mitgliedern dauern sie höchstens 6 Tage, der nächste 682.
AUSSCHLAG_HOECHSTENS = 20
#: So viele Zeilen darf ein Split neben seinem Tag im Feed liegen.
VERSATZ_ZEILEN = 5
VERSATZ_TOLERANZ = 0.15
BLEIBT = 0.05
BLEIBT_ZEILEN = 3
#: Eine Zeile unter diesem Anteil des üblichen Umsatzes belegt keinen Kurs.
DUENN = 0.02
DUENN_FENSTER = 60
DUENN_MINDESTENS = 10
DUENN_HOECHSTENS = 5
ANDERER_KURS = float(np.log(1.4))
#: Kein Papier verdreifacht sich an einem Tag und steht am nächsten wieder dort.
EINZELNE_ZEILE = float(np.log(3.0))


PLATZHALTER = 999_999.0


def _log(x: np.ndarray) -> np.ndarray:
    aus = np.full(len(x), np.nan)
    gut = np.isfinite(x) & (x > 0) & (x < PLATZHALTER)
    aus[gut] = np.log(x[gut])
    return aus


def fremde_zeilen(close: np.ndarray, volume: np.ndarray | None) -> np.ndarray:
    """Maske der Zeilen, die nicht zu dieser Reihe gehören."""
    lc = _log(close)
    n = len(lc)
    # EODHDs Platzhalter „kein Kurs ermittelbar" (999999,9999) ist kein Kurs.
    raus = np.nan_to_num(close, nan=0.0) >= PLATZHALTER
    if n < 3:
        return raus
    d = np.diff(lc)
    with np.errstate(invalid="ignore"):
        raus[1:-1] |= (
            (np.abs(d[:-1]) > EINZELNE_ZEILE)
            & (np.abs(d[1:]) > EINZELNE_ZEILE)
            & (np.abs(d[:-1] + d[1:]) < BRUCH)
        )
    # Wechseln zwei Niveaus täglich ab (``DIC``), ist jede Zeile verdächtig und
    # keine der beiden Seiten die richtige. Das entscheidet das Register.
    allein = raus.copy()
    allein[1:] &= ~raus[:-1]
    allein[:-1] &= ~raus[1:]
    raus = allein
    if volume is None:
        return raus

    # Nur wo überhaupt ein großer Sprung steht, lohnt der Blick auf den Umsatz.
    with np.errstate(invalid="ignore"):
        if not (np.abs(d) > ANDERER_KURS).any():
            return raus
    # Listen statt Arrays: einzeln gelesen sind sie ein Vielfaches schneller.
    v = np.nan_to_num(volume.astype(float), nan=0.0).tolist()
    kurs = lc.tolist()
    schon = raus.tolist()
    letzter = float("nan")
    gehandelt: list[float] = []
    # Zeilen mit wenig Umsatz auf anderem Kurs, über die erst die nächste
    # gewöhnliche Zeile entscheidet: liegt sie woanders, waren sie fremd.
    # Bleibt der Kurs dort oder hält der dünne Umsatz an, hat sich die Stückzahl
    # geändert, und die Zeilen sind echt.
    offen: list[int] = []
    for i in range(n):
        if schon[i] or kurs[i] != kurs[i]:
            continue
        anders = abs(kurs[i] - letzter) > ANDERER_KURS  # NaN vor der ersten Zeile: nein
        if v[i] <= 0:
            raus[i] = anders
            continue
        if anders:
            # Der Median nur hier: für jede Zeile gerechnet kostete er mehr als
            # die ganze übrige Bereinigung.
            zuletzt = gehandelt[-DUENN_FENSTER:]
            if len(zuletzt) >= DUENN_MINDESTENS and v[i] < DUENN * float(np.median(zuletzt)):
                offen.append(i)
                if len(offen) <= DUENN_HOECHSTENS:
                    continue
                gehandelt = [v[k] for k in offen[:-1]]
        # Auch wenn der Kurs weder zurückkehrt noch bei den dünnen Zeilen bleibt,
        # stützt ihn niemand.
        if offen and abs(kurs[i] - kurs[offen[-1]]) > ANDERER_KURS:
            raus[offen] = True
        offen = []
        letzter = kurs[i]
        gehandelt.append(v[i])
    return raus


def spaetere_splits(tage: list, splits: dict) -> np.ndarray:
    """Je Zeile das Produkt aller Splits **nach** diesem Tag.

    ``splits`` ist der Feed des Papiers, auch über das Ende der Reihe hinaus: der
    Anbieter hat mit allem umgerechnet, was bis zum Ladetag geschah.
    """
    aus = np.ones(len(tage))
    for tag, faktor in splits.items():
        aus[: bisect_left(tage, tag)] *= faktor
    return aus


def dividenden_je_damaliger_aktie(
    close: np.ndarray,
    adjusted: np.ndarray | None,
    betrag: np.ndarray,
    split: np.ndarray,
    spaeter: np.ndarray,
) -> np.ndarray:
    """Rechnet Ausschüttungen von heutigen auf damalige Aktien um.

    **Gemessen am 2026-12-22** an 9.135 Dividendentagen mit späterem Split
    (``us_top500_liquid_v4``): umgerechnet stimmen 95,9 % mit der bereinigten
    Spalte des Anbieters überein, unverändert 40,8 %. ``C`` zahlte 2008 0,32 $,
    im Feed stehen 3,20 $ (Zusammenlegung 2011). ``AAPL`` zahlte 2012 2,65 $,
    im Feed stehen 0,0946 $.

    Einzelne Zeilen sind im Feed schon je damaliger Aktie (``FLG`` 2008 bis
    2018). Sie bleiben, wenn die Anbieterspalte die unveränderte Zahl stützt und
    die umgerechnete nicht.

    **Kein Blick in die Zukunft.** Der spätere Split macht nur rückgängig, was
    der Anbieter hineingerechnet hat. Heraus kommt der Betrag, der damals auf
    dem Konto lag.
    """
    aus = betrag * spaeter
    if adjusted is None or not (betrag > 0).any():
        return aus
    with np.errstate(invalid="ignore", divide="ignore"):
        kurve = np.where(adjusted > 0, adjusted, np.nan) / np.where(close > 0, close, np.nan)
        vortag = np.concatenate([[np.nan], close[:-1]])
        zeuge = 1.0 - np.concatenate([[np.nan], kurve[:-1] / kurve[1:]]) * split
        unveraendert = np.abs(np.log(betrag / vortag / zeuge))
        umgerechnet = np.abs(np.log(aus / vortag / zeuge))
    bleibt = (zeuge > ZEUGE_AB) & (unveraendert < ZEUGE_NAH) & (umgerechnet > ZEUGE_NAH)
    return np.where(bleibt, betrag, aus)


@dataclass
class Ergebnis:
    """``split``: je Zeile der Faktor, mit dem bereinigt wird."""

    split: np.ndarray
    #: ``(Zeile, Regel)``
    eingriffe: list[tuple[int, str]] = field(default_factory=list)


def pruefe_splits(
    close: np.ndarray,
    adjusted: np.ndarray | None,
    split: np.ndarray,
    dividende: np.ndarray | None = None,
    entschieden: np.ndarray | None = None,
) -> Ergebnis:
    """Die Splits des Feeds, geprüft an dem, was der Kurs an dem Tag tat.

    Tage mit einer Sonderausschüttung bleiben unberührt: dort fällt der Kurs
    um den Betrag, und ``adjust_ohlcv`` rechnet ihn schon heraus (``KDP``
    2018-07-10, 103,75 $ je Aktie). Ebenso Zeilen, zu denen das Register schon
    etwas sagt (``entschieden``).
    """
    lc = _log(close)
    ls = np.log(np.where(split > 0, split, 1.0))
    n = len(lc)
    aus = Ergebnis(split=split.astype(float).copy())
    if n < 2:
        return aus
    roh = np.concatenate([[np.nan], np.diff(lc)])
    wir = roh + ls
    f = (_log(adjusted) - lc) if adjusted is not None else np.full(n, np.nan)
    df = np.concatenate([[np.nan], np.diff(f)])
    anbieter = roh + df
    with np.errstate(invalid="ignore"):
        kandidaten = np.flatnonzero(np.abs(wir) > MINDESTGEWINN)
    if dividende is not None:
        vortag = np.concatenate([[np.nan], close[:-1]])
        with np.errstate(invalid="ignore", divide="ignore"):
            sonder = np.nan_to_num(dividende / vortag) > SONDERAUSSCHUETTUNG
        kandidaten = [i for i in kandidaten if not sonder[i]]
    if entschieden is not None:
        kandidaten = [i for i in kandidaten if not entschieden[i]]
    for i in kandidaten:
        ziel, regel = wir[i], ""
        if abs(ls[i]) >= KLEINSTER_SPLIT and abs(roh[i]) < abs(ziel) - MINDESTGEWINN:
            ziel, regel = roh[i], SPLIT_NICHT_IM_KURS
        if (
            np.isfinite(anbieter[i])
            and abs(roh[i]) > BRUCH
            and abs(df[i]) > BRUCH
            and abs(anbieter[i]) < 0.5 * abs(ziel)
            and abs(anbieter[i]) < abs(ziel) - MINDESTGEWINN
        ):
            danach = f[i + 1 : i + 1 + BLEIBT_ZEILEN]
            danach = danach[np.isfinite(danach)]
            if len(danach) and bool((np.abs(danach - f[i]) < BLEIBT).all()):
                ziel, regel = anbieter[i], AKTION_FEHLT
        if regel == SPLIT_NICHT_IM_KURS:
            von, bis = max(1, i - VERSATZ_ZEILEN), min(n, i + VERSATZ_ZEILEN + 1)
            for j in sorted(range(von, bis), key=lambda j: abs(j - i)):
                if j != i and ls[j] == 0 and abs(roh[j] + ls[i]) < VERSATZ_TOLERANZ:
                    aus.split[j] = float(np.exp(ls[i]))
                    break
        if regel:
            aus.split[i] = float(np.exp(ziel - roh[i]))
            aus.eingriffe.append((int(i), regel))
    return aus


__all__ = [
    "AKTION_FEHLT",
    "SPLIT_NICHT_IM_KURS",
    "Ergebnis",
    "dividenden_je_damaliger_aktie",
    "fremde_zeilen",
    "pruefe_splits",
    "spaetere_splits",
]
