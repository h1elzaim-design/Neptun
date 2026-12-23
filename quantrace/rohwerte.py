"""Was kostete das Papier an dem Tag, und wie viel davon wurde gehandelt?

Der Kursfeed beantwortet das für lebende US-Aktien. Für einen Teil der
gestrichenen und für alle fremdgelisteten Papiere tut er es nicht, und beides
sieht in den Zahlen gesund aus. Dieses Modul rechnet für ``quantrace.screen``
drei Dinge aus einem Fenster von Rohzeilen aus. Es liest nichts und kennt
keinen Lake.

## 1 · Der Rasterfaktor ``R``: steht der Kurs auf der damaligen Preisstufe?

Bei vielen Papieren mit späterer Zusammenlegung ist ``close`` schon mit deren
Faktor hochgerechnet. Der Feed zeigt Biopure (``BPURQ``) am 2002-07-03 mit
198,90 $ statt 6,63 $. Verraten wird das durch die Preisstufe: US-Aktien
schließen seit dem 2001-04-09 auf vollen Cent, davor auf Sechzehnteln oder
feiner. Ein mit 30 multiplizierter Schlusskurs liegt auf dem 30-fachen Raster.
Das ist an den Schlusskursen des Fensters ablesbar, ohne einen Blick darüber
hinaus.

## 2 · Der Umsatz des Tages

``volume`` steht auf einer späteren Stückzahl, ``close`` nicht (ADR-013, #296).
``close * volume / S`` mit dem Split-Faktor ``S`` rechnet das zurück. Für
Zusammenlegungen (Faktor unter 1) ist die Division nur richtig, wenn die
Stückzahl wirklich umgerechnet wurde; bei rund einem Fünftel wurde sie es
nicht (``docs/messungen/volumenbasis_2026-12-15.md``). Dort zählt der Faktor
nur mit Nachweis, sonst die kleinere Zahl.

``S`` enthält Splits **nach** dem Stichtag. Das ist kein Blick in die Zukunft,
sondern dessen Rücknahme: der Lieferant hat sie in ``volume`` eingerechnet,
und erst die Division ergibt wieder die Zahl, die am Tag selbst galt.

## 3 · Handelslücken

Eine liquide US-Aktie handelt an jedem US-Handelstag. Ein fremdgelistetes
Papier fehlt an den Feiertagen seiner Heimat.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

#: Bis hierhin entscheidet der Losnachweis: 55 bis 73 % aller Papiere ohne
#: Split stehen zwischen 2000 und 2002 durchweg in vollen Hundert.
LOSE_BIS = date(2003, 1, 1)

#: Ab hier notieren alle US-Börsen dezimal (Nasdaq zuletzt).
DEZIMAL_AB = date(2001, 4, 9)

#: Kleinste Preisstufe vor der Umstellung, auf die sich der Test verlässt.
#: Feinere (1/32, 1/64) gab es, sie stehen in ``_STUFEN_ALT``.
STUFE_ALT = 1 / 16
STUFE = 0.01

#: So viele verschiedene Schlusskurse braucht das Fenster. Mit weniger lägen
#: auch zufällige Werte auf einem gemeinsamen Raster.
RASTER_MIN_WERTE = 8

#: Anteil der Schlusskurse auf dem Raster. Für „wahrer Kurs unter der
#: Mindestgrenze" reichen 90 %; der Test verlangt dort ein so grobes Raster,
#: dass er an keinem echten Papier anschlug.
RASTER_ANTEIL_GROB = 0.90
#: Für ein feines Raster (wahrer Kurs über der Grenze) sind es 98 %: teure
#: Aktien schließen oft auf runden Beträgen. NVR kommt so auf 90 bis 97 %, die
#: hochgerechneten Papiere (HUN, RFMD, THQI) auf 100 %.
RASTER_ANTEIL_FEIN = 0.98
#: Für Faktoren, die als spätere Zusammenlegung im Split-Feed stehen, reichen
#: wieder 90 %: der Faktor ist dann nicht erraten.
RASTER_ANTEIL_BELEGT = 0.90
#: So weit weicht der Faktor des Lieferanten vom Verhältnis im Feed ab:
#: Evergreen Solar (``ESLRQ``) steht auf 5,9988 statt 6, Avanex auf 14,9925
#: statt 15.
RASTER_ABWEICHUNG = 0.001
#: Oberhalb dieses wahren Kurses wird kein feines Raster mehr gesucht. BRK-A
#: schließt auf vollen 100 $ und ist trotzdem echt.
RASTER_MAX_KURS = 100.0
#: Übliche Zusammenlegungsfaktoren, die auch **ohne** Eintrag im Feed und mit
#: Spiel gesucht werden (Exchange Applications, Blue Martini). Hier gilt eine
#: Schwelle zwischen „belegt" und „geraten".
RASTER_UEBLICH = (4.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0)
RASTER_ANTEIL_UEBLICH = 0.95
#: Diese Faktoren zählen nur mit Eintrag im Feed. Von Oktober 2016 bis
#: September 2018 notierten rund 1.200 US-Aktien im Tick-Size-Pilotprogramm
#: der SEC in Schritten von 5 Cent; ``BLUE`` liegt Anfang 2018 zu 100 % auf dem
#: 5-fachen Raster und stand trotzdem wirklich bei 178 $.
RASTER_NUR_BELEGT = (5.0,)
RASTER_MAX_FAKTOR = 200

#: Ein Tag ist eine Lücke, wenn die gehandelten Nachbartage im Mittel diesen
#: Umsatz hatten. Dünn gehandelte Papiere lassen von selbst Tage aus, auch
#: spätere Großwerte: DraftKings war bis April 2020 ein kaum gehandelter
#: Börsenmantel mit 45 Tagen ohne Umsatz.
LUECKE_MIN_UMSATZ = 5_000_000.0
#: Längere Lücken sind Aussetzungen oder Löcher im Feed, keine Feiertage.
LUECKE_MAX_LAENGE = 5
#: Fehlen an einem Tag so viele Papiere, fehlt der Feed.
AUSFALL_ANTEIL = 0.02

#: Über diesen Faktor wird kein Umsatz angehoben. So große Zusammenlegungen
#: sind meist Umtausche nach einer Insolvenz; ein Fehler dort stünde auf Rang 1.
HOCH_MAX = 50.0

#: Nachweis über die Handelseinheit: so viele Tage müssen passen.
LOS_ANTEIL = 0.95
#: Bis zu diesem Faktor unterscheidet die Rundung der umgerechneten Stückzahl
#: noch zwischen vollen Hundert und Zufall.
LOS_MAX_FAKTOR = 20.0


def _anteil(kurse: np.ndarray, stufen: np.ndarray) -> np.ndarray:
    """Anteil der Kurse auf dem Raster, je Stufe.

    Die Toleranz deckt die Rundung des Feeds (halber Cent) und ist nie mehr
    als ein Zehntel der Stufe.
    """
    t = stufen[:, None]
    x = kurse[None, :]
    abstand = np.abs(x - np.round(x / t) * t)
    return (abstand <= np.minimum(0.0051 + 1e-6 * x, 0.1 * t)).mean(axis=1)


def _alte_stufe(faktor: float) -> float:
    """Feinste brauchbare Stufe vor 2001 für einen Faktor.

    Das hochgerechnete Raster muss gröber sein als jedes, das eine echte Aktie
    damals benutzte: mindestens 3/16 $.
    """
    for stufe, ab in ((1 / 64, 12), (1 / 32, 6), (1 / 16, 3)):
        if faktor >= ab:
            return stufe
    return np.inf


def _anteil_belegt(kurse: np.ndarray, k: float, *, dezimal: bool, sf: float) -> float:
    """Bester Anteil auf dem ``k``-fachen Raster, mit etwas Spiel im Faktor."""
    stufe = (STUFE if dezimal else _alte_stufe(k)) * k * sf
    if k < 1.9 or not np.isfinite(stufe):
        return 0.0
    # Fein genug, dass sich der Kurs je Schritt um höchstens ein Zwanzigstel
    # der Stufe gegen das Raster verschiebt.
    schritte = int(np.ceil(kurse.max() / stufe * 2 * RASTER_ABWEICHUNG * 20)) | 1
    nah = stufe * np.linspace(1 - RASTER_ABWEICHUNG, 1 + RASTER_ABWEICHUNG, max(3, schritte))
    return float(_anteil(kurse, nah).max())


def rasterfaktor(
    kurse: np.ndarray,
    *,
    min_price: float,
    dezimal: bool = True,
    split_faktor: float = 1.0,
    kandidaten: tuple[float, ...] = (),
) -> float:
    """Um welchen Faktor die Schlusskurse über ihrer Preisstufe liegen.

    ``1.0`` heißt: kein Hinweis. ``inf`` heißt: das Raster ist so grob, dass
    der wahre Kurs unter ``min_price`` liegt; der genaue Faktor ist dann
    gleichgültig.

    ``split_faktor`` ist das Produkt der späteren Splits über 1. Der Feed
    leitet manche Kurse aus der bereinigten Reihe ab und rundet dabei auf Cent
    von heute: Celgene steht 2001 auf einem Raster von 0,08 $, weil danach
    dreimal 2:1 gesplittet wurde. Das ist Rundung, keine Hochrechnung.
    ``kandidaten`` sind Faktoren späterer Zusammenlegungen aus dem Split-Feed.
    """
    kurse = np.asarray(kurse, dtype=float)
    kurse = kurse[np.isfinite(kurse) & (kurse > 0)]
    if len(np.unique(kurse)) < RASTER_MIN_WERTE:
        return 1.0
    letzter = float(kurse[-1])
    sf = max(1.0, float(split_faktor))
    grund = STUFE if dezimal else STUFE_ALT

    # Grob: gibt es eine Stufe, bei der weniger als `min_price` Preisstufen in
    # den Kurs passen? Jedes gröbere Raster hat einen Teiler in [t, 2t), ein
    # Suchlauf über diese eine Oktave genügt.
    t = max(letzter * grund / min_price * 1.001, 1.5 * sf * STUFE, 1.001 * grund)
    if (_anteil(kurse, np.geomspace(t, 2 * t, 3000)) >= RASTER_ANTEIL_GROB).any():
        return float("inf")

    belegt = 1.0
    for k in kandidaten:
        if _anteil_belegt(kurse, k, dezimal=dezimal, sf=sf) >= RASTER_ANTEIL_BELEGT:
            belegt = max(belegt, float(k))
    if belegt > 1:
        return belegt
    for k in RASTER_UEBLICH:
        if (
            min_price <= letzter / k <= RASTER_MAX_KURS
            and _anteil_belegt(kurse, k, dezimal=dezimal, sf=sf) >= RASTER_ANTEIL_UEBLICH
        ):
            belegt = k
    if belegt > 1:
        return belegt

    faktoren = np.arange(3, RASTER_MAX_FAKTOR + 1, dtype=float)
    faktoren = faktoren[~np.isin(faktoren, RASTER_NUR_BELEGT)]
    faktoren = faktoren[(letzter / faktoren >= min_price) & (letzter / faktoren <= RASTER_MAX_KURS)]
    if not len(faktoren):
        return 1.0
    stufen = np.array([STUFE if dezimal else _alte_stufe(f) for f in faktoren]) * faktoren * sf
    gut = np.isfinite(stufen)
    if not gut.any():
        return 1.0
    treffer = np.zeros(len(faktoren), dtype=bool)
    treffer[gut] = _anteil(kurse, stufen[gut]) >= RASTER_ANTEIL_FEIN
    return float(faktoren[treffer].max()) if treffer.any() else 1.0


@dataclass(frozen=True)
class Splits:
    """Splits eines Papiers, aufsteigend nach Ex-Tag.

    ``nachweis`` sagt je Zusammenlegung, was am Ex-Tag gemessen wurde
    (``scripts/messe_split_stueckzahl.py``), oder ``None``:

    * ``mit``: der Kurs springt, die Stückzahl nicht. Kurs roh, Stückzahl
      umgerechnet. Der Regelfall.
    * ``voll``: beide springen nicht. Kurs hochgerechnet und Stückzahl
      umgerechnet, oder die Zusammenlegung gab es nie.
    * ``roh``: die Stückzahl springt, ist also nicht umgerechnet.
    * ``gegen``: die Stückzahl springt doppelt, ist falsch herum gerechnet.
    """

    tage: np.ndarray
    faktoren: np.ndarray
    nachweis: tuple[str | None, ...] = ()

    def nach(self, tag: np.datetime64) -> tuple[np.ndarray, list[str | None]]:
        ab = int(np.searchsorted(self.tage, tag, side="right"))
        modi = list(self.nachweis) or [None] * len(self.faktoren)
        return self.faktoren[ab:], modi[ab:]


KEINE_SPLITS = Splits(np.array([], dtype="datetime64[ns]"), np.array([], dtype=float))


def _volle_lose(stueck: np.ndarray, faktor: float) -> float:
    """Anteil der Tage, deren Stückzahl mal ``faktor`` volle Hundert ergibt."""
    x = stueck * faktor / 100.0
    return float((np.abs(x - np.round(x)) <= max(0.0051 * faktor, 1e-3)).mean())


def _stueck_modus(
    stueck: np.ndarray,
    faktor: float,
    belegt: str | None,
    *,
    hochgerechnet: bool,
    in_losen: bool = False,
) -> str:
    """Wie ``volume`` zur Stückzahl des Tages steht: ``mit``, ``roh``, ``gegen``.

    ``mit``: durch den Zusammenlegungsfaktor geteilt, wie es richtig wäre.
    ``roh``: unverändert. ``gegen``: mit ihm **multipliziert**, der Fehler von
    Horizon Offshore (``HOFF``, 25-fach). Bis etwa 2007 meldeten die Börsen in
    vollen Hundert, und daran ist es im Fenster selbst ablesbar. Danach
    entscheidet ``belegt``. Bleibt es offen, steht hier ``offen``.

    ``hochgerechnet``: der Kurs steht nachweislich auf dem groben Raster. Nur
    dann ist ``gegen`` auch ohne volle Lose glaubhaft.
    """
    stueck = stueck[stueck > 0]
    if not len(stueck):
        return "offen"
    if faktor >= 3 and _volle_lose(stueck, 1.0 / faktor) >= LOS_ANTEIL:
        return "gegen"
    if _volle_lose(stueck, 1.0) >= LOS_ANTEIL:
        return "roh"
    mit = faktor <= LOS_MAX_FAKTOR and _volle_lose(stueck, faktor) >= LOS_ANTEIL
    ganz = faktor >= 3 and (
        float((np.abs(stueck / faktor - np.round(stueck / faktor)) < 2e-3).mean()) >= LOS_ANTEIL
    )
    if mit and ganz and (hochgerechnet or belegt == "gegen"):
        # Volle Zehner bei Faktor 10 passen auf beides: volle Hundert durch
        # zehn (Citigroup) und ganze Stücke mal zehn (Expressjet, Thornburg
        # 2007). Hier entscheidet der Ex-Tag. Ohne ihn hilft die Zeit: solange
        # in vollen Hundert gemeldet wurde, wären mit zehn malgenommene Stücke
        # volle Tausend und oben schon erkannt. Nortel fehlte sonst 2000 bis
        # 2002, Commerce One und InfoSpace ebenso.
        if belegt == "gegen":
            return "gegen"
        return "mit" if in_losen else "offen"
    if mit:
        return "mit"
    if ganz and hochgerechnet:
        return "gegen"
    # Bei hochgerechnetem Kurs heißt der Nachweis der Umrechnung „voll"; ein
    # „mit" widerspräche dem Raster.
    return {"voll": "mit", "roh": "roh", "gegen": "gegen"}.get(belegt or "", "offen")


@dataclass(frozen=True)
class Kennzahl:
    """Was ein Papier im Fenster wirklich kostete und umsetzte."""

    rasterfaktor: float
    kurs: float
    umsatz: float
    split_faktor: float
    stueck_modus: str


def kennzahl(
    tage: np.ndarray,
    close: np.ndarray,
    adjusted: np.ndarray,
    volume: np.ndarray,
    *,
    splits: Splits = KEINE_SPLITS,
    min_price: float,
    raster: bool = True,
) -> Kennzahl:
    """Wahrer Kurs am Fensterende und Median des wahren Tagesumsatzes.

    Drei Fälle:

    * **Nur Splits über 1 danach.** ``close * volume / S``. Trägt die
      bereinigte Reihe des Lieferanten einen Split nicht, den der Feed führt
      (BJS, TXU: ``adjusted_close == close`` trotz 2:1), ist auch ``volume``
      nicht umgerechnet; deshalb die größere der beiden Untergrenzen ``close *
      volume / S`` und ``adjusted_close * volume``.
    * **Zusammenlegung danach, Kurs roh.** Der Faktor zählt nur mit Nachweis.
      Ohne ihn bleibt ``close * volume``, höchstens zu klein.
    * **Kurs hochgerechnet (R > 1).** Der Kurs wird durch ``R`` geteilt, die
      Stückzahl je nach Modus. Offen heißt hier: der kleinste der drei Werte.
    """
    ende = tage[-1]
    danach, belegt = splits.nach(ende)
    vor = float(np.prod(danach[danach > 1])) if len(danach) else 1.0
    rueck = [(f, b) for f, b in zip(danach, belegt, strict=True) if f < 1]
    kandidaten: list[float] = []
    p = 1.0
    for f, _ in rueck:
        kandidaten.append(1 / f)
        p /= f
        kandidaten.append(p)
    r = 1.0
    if raster:
        r = rasterfaktor(
            close,
            min_price=min_price,
            dezimal=pd.Timestamp(ende).date() >= DEZIMAL_AB,
            split_faktor=vor,
            kandidaten=tuple(kandidaten),
        )
    if np.isinf(r):
        return Kennzahl(r, 0.0, 0.0, vor, "gleichgültig")

    # Splits, die noch im Fenster liegen, wirken nur auf die Tage davor.
    s_je_tag = np.ones(len(tage))
    for t, f in zip(splits.tage, splits.faktoren, strict=True):
        if f > 1:
            s_je_tag = np.where(tage < t, s_je_tag * f, s_je_tag)
    roh = close * volume

    if r > 1:
        modus = _stueck_modus(
            volume,
            r,
            _einig([b for _, b in rueck]),
            hochgerechnet=True,
            in_losen=pd.Timestamp(ende).date() < LOSE_BIS,
        )
        teiler = {"mit": 1.0, "roh": r}.get(modus, r * r)
        umsatz = roh / s_je_tag / teiler
    elif rueck:
        k = float(np.prod([1 / f for f, _ in rueck]))
        belegt_k = _einig([b for _, b in rueck])
        modus = _stueck_modus(
            volume, k, belegt_k if belegt_k == "gegen" else None, hochgerechnet=False
        )
        if modus == "gegen":
            # Die Stückzahl ist hochgerechnet. Der Kurs ist es nicht immer:
            # Thornburg (``TMA``) steht 2004 richtig mit 27 $ bei zehnfacher
            # Stückzahl. Erst wenn auch das Raster in diese Richtung zeigt,
            # wird der Kurs mit geteilt.
            umsatz = roh / s_je_tag / k
            dezimal = pd.Timestamp(ende).date() >= DEZIMAL_AB
            if raster and _anteil_belegt(close, k, dezimal=dezimal, sf=vor) >= 0.5:
                r = k
                umsatz = umsatz / k
        elif modus == "mit" and belegt_k == "voll":
            # Am Ex-Tag springen weder Kurs noch Stückzahl, und die Stückzahl
            # ist nachweislich umgerechnet: dann ist es der Kurs auch. EXCO
            # (``XCOOQ``) steht 2008 mit 529,95 $ im Feed und stand bei 35,33 $.
            r = k
            umsatz = roh / s_je_tag
        elif modus == "mit" and k <= HOCH_MAX:
            umsatz = roh / s_je_tag * k
        elif modus in ("roh", "mit"):
            umsatz = roh / s_je_tag
        else:
            hoch = float(np.prod([1 / f for f, b in rueck if b == "mit"]))
            if hoch > HOCH_MAX:
                hoch = 1.0
            runter = float(np.prod([1 / f for f, b in rueck if b == "gegen"]))
            umsatz = roh / s_je_tag * hoch / runter
            modus = "belegt" if hoch * runter > 1 else "offen"
    else:
        modus = "mit"
        umsatz = np.minimum(roh, np.maximum(roh / s_je_tag, adjusted * volume))
    return Kennzahl(r, float(close[-1] / r), float(np.median(umsatz)), vor, modus)


def _einig(werte: list[str | None]) -> str | None:
    return werte[0] if werte and all(w == werte[0] for w in werte) else None


def liquide_luecken(umsatz: pd.DataFrame) -> pd.Series:
    """Je Papier: wie oft reißt es mitten in liquidem Handel ab?

    Gezählt werden **Unterbrechungen**, nicht Tage. Bei Umbenennungen und
    Abspaltungen fehlt im Feed gern eine Börsenwoche am Stück (Noble 2014,
    Liberty Media 2013); das ist eine Unterbrechung. Fremde Feiertage liegen
    einzeln übers Jahr verteilt.

    ``umsatz`` hat eine Zeile je Session und eine Spalte je Papier, ``NaN`` für
    keine Zeile. Ein Tag mit Stückzahl 0 zählt wie ein fehlender, der Feed
    führt fremde Feiertage auf beide Arten. Nicht gezählt werden:

    * Tage vor der ersten und nach der letzten Zeile,
    * Tage, an denen über ``AUSFALL_ANTEIL`` der Papiere fehlen,
    * Lücken über ``LUECKE_MAX_LAENGE`` Sessions,
    * Lücken in dünnem Handel (``LUECKE_MIN_UMSATZ``).
    """
    if umsatz.empty:
        return pd.Series(dtype=int)
    u = umsatz.to_numpy(dtype=float)
    da = np.isfinite(u) & (u > 0)
    n, m = u.shape
    zeile = np.arange(n)[:, None]
    erst = np.where(da.any(axis=0), da.argmax(axis=0), n)
    letzt = n - 1 - da[::-1].argmax(axis=0)
    lebt = (zeile >= erst) & (zeile <= letzt)
    fehlt = lebt & ~da
    lebend = lebt.sum(axis=1)
    ausfall = fehlt.sum(axis=1) > AUSFALL_ANTEIL * np.maximum(lebend, 1)
    if m < 50:
        # Unter 50 Papieren wäre schon eines ein Ausfall.
        ausfall[:] = False
    zahl = np.zeros(m, dtype=int)
    for j in np.flatnonzero(fehlt.any(axis=0)):
        tage = np.flatnonzero(fehlt[:, j])
        gehandelt = np.flatnonzero(da[:, j])
        for lauf in np.split(tage, np.flatnonzero(np.diff(tage) > 1) + 1):
            if len(lauf) > LUECKE_MAX_LAENGE:
                continue
            i = int(np.searchsorted(gehandelt, lauf[0]))
            nachbarn = u[gehandelt[max(0, i - 5) : i + 5], j]
            if np.median(nachbarn) < LUECKE_MIN_UMSATZ:
                continue
            zahl[j] += int((~ausfall[lauf]).any())
    return pd.Series(zahl, index=umsatz.columns)


@dataclass(frozen=True)
class Ausschluss:
    """Ein von Hand belegter Ausschluss, begrenzt auf einen Zeitraum.

    Begrenzt, weil Kürzel wiederverwendet werden: ``KEG`` ist bis 2008 im Feed
    ein fremdes Papier und später Key Energy Services.
    """

    code: str
    von: date
    bis: date
    grund: str = ""
    beleg: str = field(default="", compare=False)

    def gilt(self, stichtag: date) -> bool:
        return self.von <= stichtag <= self.bis


def ausschluesse_lesen(cfg: Mapping[str, object]) -> tuple[Ausschluss, ...]:
    """Die YAML-Liste prüfen und umwandeln. Jede Zeile braucht einen Beleg."""
    out = []
    for z in cfg.get("ausschluesse") or []:  # type: ignore[union-attr]
        fehlend = [k for k in ("code", "von", "bis", "grund", "beleg") if not z.get(k)]
        if fehlend:
            raise ValueError(f"Ausschluss {z.get('code', '?')}: es fehlt {', '.join(fehlend)}")
        von, bis = (
            w if isinstance(w, date) else date.fromisoformat(str(w)) for w in (z["von"], z["bis"])
        )
        if von > bis:
            raise ValueError(f"Ausschluss {z['code']}: {von} liegt nach {bis}")
        out.append(Ausschluss(str(z["code"]).upper(), von, bis, str(z["grund"]), str(z["beleg"])))
    return tuple(out)
