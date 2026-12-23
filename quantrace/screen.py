"""Universum als **Regel zu einem Stichtag** statt als abgetippte Liste.

Eine heute geschriebene Symbolliste ist eine Liste von Überlebenden. Das ist
kein Vorwurf an den Schreiber — es ist eine Eigenschaft des Zeitpunkts: wer
2008 pleiteging, steht in keinem Screener von 2026. Deshalb misst dieses Modul
den **Querschnitt zum Stichtag**: welche Papiere handelten am 30.06.2007 über
5 Mio. $ am Tag? Die Antwort enthält Lehman Brothers.

## Die eine Regel, die dieses Modul einhält

**Es wird keine Partition gelesen, deren Datum nach dem Stichtag liegt.**

Das ist die gesamte Point-in-time-Garantie, und sie ist billig zu halten,
solange sie an *einer* Stelle steht: ``_fenster()`` filtert die Tagesliste, und
alles andere sieht nur noch, was übrig bleibt. ``test_screen.py`` legt eine
Partition *nach* dem Stichtag mit absurden Werten an — taucht sie im Ergebnis
auf, ist die Garantie gebrochen und der Test rot.

## Warum Median und nicht Mittelwert

Ein einzelner Block-Trade hebt das mittlere Dollarvolumen eines sonst toten
Papiers über jede Schwelle. Der Median über ~60 Handelstage fragt stattdessen:
*handelt das hier üblicherweise?* — und genau das ist die Frage, die hinter
einer Liquiditätsschwelle steht.

## Was der Trichter beantwortet

„Warum sind in meinem Universum nur drei Namen?" ist sonst eine Stunde Arbeit.
``ScreenResult.funnel`` zählt je Stufe mit, wie viele Kandidaten dort
ausschieden — in fester Reihenfolge, damit die Zahlen sich addieren.

## Zwei Formen, und die zweite ist die ehrlichere

``screen()`` liefert einen **Schnappschuss** zum Stichtag: korrekt für den Tag,
an dem er gezogen wurde, und danach zunehmend veraltet, weil Neuemissionen nie
hinzukommen. Wer 2000 screent und bis 2009 backtestet, handelt neun Jahre lang
einen Korb, den es nach 2000 nie wieder gab — kein Google (IPO 2004), kein
Tesla (2010).

``reconstitute()`` wertet dieselbe Regel **alle N Monate neu** aus und führt
eine zeitvariable Mitgliedschaft, so wie ein Index es tut (#255). Die
Point-in-time-Garantie gilt dabei je Stichtag unverändert: keiner der Läufe
liest über seinen eigenen Stichtag hinaus, und keiner weiß vom anderen.

Die Zahl, an der man die beiden Formen gegeneinander abwägt, ist
``Reconstitution.drift``: wie viel des ersten Korbs die Regel am letzten
Stichtag nicht mehr wählt. Solange sie klein ist, war der Schnappschuss
vertretbar. Ist sie es nicht, hat sie es nie verraten — genau deshalb wird sie
gemessen.

Durchgesetzt wird die Mitgliedschaft nicht hier, sondern beim Lesen:
``quantrace.membership``.
"""

from __future__ import annotations

import logging
import re
from calendar import monthrange
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from quantrace import rohwerte, storage
from quantrace.bulk_read import EODHD_NULL_PRICE_SENTINEL
from quantrace.instruments import US_EQUITY_PREFIX
from quantrace.resolve import DEFAULT_ACTIVE_TOLERANCE_DAYS

if TYPE_CHECKING:  # pragma: no cover - nur für Typannotationen
    from quantrace.membership import Membership

log = logging.getLogger(__name__)

#: Handelstage im Rückblickfenster. 60 ≈ ein Quartal — lang genug, dass ein
#: einzelner ruhiger Monat das Bild nicht kippt, kurz genug, dass ein Papier,
#: das gerade erst liquide wurde, nicht ein Jahr lang draußen bleibt.
DEFAULT_LOOKBACK_DAYS = 60

#: Anteil der Fenstertage, an denen ein Papier gehandelt haben muss. Fängt
#: frische Emissionen und ausgesetzte Titel ab, ohne einen einzelnen
#: Feiertagsausfall zu bestrafen.
DEFAULT_MIN_COVERAGE = 0.8

#: Unterste Liquiditätsschwelle, die dieses Projekt zu bepreisen wagt. Darunter
#: ist keine statische bps-Zahl mehr ehrlich — siehe ``costs.class_for_liquidity``.
MIN_SUPPORTED_DOLLAR_VOLUME = 1_000_000.0

#: Wie weit das Rückblickfenster hinter dem Stichtag enden darf (Kalendertage).
#:
#: 30 Tage decken Feiertage, Wochenenden und einzelne fehlende Partitionen ab.
#: Alles darüber ist keine Unschärfe mehr, sondern ein anderer Zeitraum — siehe
#: ``_fenster``.
MAX_WINDOW_STALENESS_DAYS = 30

#: Höchstanteil eines Papiers am Median-Dollarvolumen des Querschnitts.
#: Begründung und Messwerte an ``ScreenCriteria.max_volume_share``.
MAX_VOLUME_SHARE = 0.05

#: Dieselbe Grenze für ``true_turnover``, siehe ``zusatzregeln``.
MAX_VOLUME_SHARE_V4 = 0.15

#: Ab wie vielen zulässigen Papieren die Anteilsgrenze überhaupt gilt.
#:
#: **Ohne diese Bedingung wäre die Grenze bei kleinen Querschnitten eine
#: Selbstzerstörung.** Tragen alle Papiere gleich viel bei, hat jedes ``1/n``:
#: bei drei Papieren also 33 %, bei zehn 10 % — beide über der 5-%-Grenze,
#: obwohl nichts kaputt ist. Der Screen verwürfe dann seinen ganzen
#: Querschnitt, und zwar am zuverlässigsten dort, wo am wenigsten Auswahl ist.
#:
#: 100 ist der Punkt, ab dem ``1/n`` (1 %) mit Abstand unter der Grenze liegt.
#: Die echten Querschnitte sind zwei bis drei Grössenordnungen darüber (12.573
#: Kandidaten zum 2000-01-03, 43.872 zum 2020-01-02); die Bedingung schützt
#: also Tests und Prototypen auf Miniatur-Lakes, nicht den Regelbetrieb.
MIN_CROSS_SECTION_FOR_SHARE = 100

#: EODHDs Sentinel für „kein Kurs ermittelbar" — kein Nullwert, sondern eine
#: konkrete Zahl, die wie ein echter Kurs aussieht. Gefunden am 2026-08-26 beim
#: Bau der ersten Point-in-Time-Universen: ein Screen zum 2007-06-29 wählte auf
#: den Rängen 1, 2, 8, 12 und 14 Papiere mit exakt diesem „Kurs" — macht daraus
#: ein Dollarvolumen im zweistelligen Milliardenbereich und verdrängt echte
#: liquide Titel (AAPL, GOOG, MSFT) aus der Top-Auswahl. `_aggregat` filtert das
#: jetzt vorne raus, nicht bloß `close > 0`.
#:
#: **In beiden Kursspalten prüfen.** Der Sentinel steht häufiger in
#: ``adjusted_close`` als in ``close``: am 2012-06-29 in 113 gegen 29 Zeilen,
#: davon 93 *nur* dort. Die erste Fassung filterte allein ``close`` — solange
#: das Dollarvolumen aus ``close`` kam, reichte das zufällig. Seit es aus
#: ``adjusted_close`` kommt (siehe ``_aggregat``), wäre es die teurere Hälfte
#: gewesen.
#:
#: Aus ``bulk_read`` importiert, nicht kopiert: dort steht die Pandas-Fassung
#: derselben Rechnung (``bulk_read.dollar_volume``), die ``_aggregat`` unten in
#: SQL spiegelt. Zwei Zahlenliterale wären zwei Wahrheiten.
_EODHD_NULL_PRICE_SENTINEL = EODHD_NULL_PRICE_SENTINEL

#: Doppelte Zeitreihen (#402): an so vielen Fenstertagen müssen zwei Codes
#: mindestens gleich sein, und …
DUPLICATE_MIN_DAYS = 20
#: … so viel der **kürzeren** der beiden Reihen. Der Nenner ist die kürzere
#: Reihe und nicht die gemeinsame Strecke — strenger, weil die gemeinsame
#: Strecke nie länger ist als die kürzere Reihe.
DUPLICATE_MIN_SHARE = 0.9
#: „Gleich" an einem Tag heisst: derselbe Schlusskurs auf den Cent, **oder**
#: dieselbe Stückzahl bis auf ``DUPLICATE_VOLUME_TOLERANCE`` bei einem Kurs
#: (roh oder adjustiert) bis auf ``DUPLICATE_PRICE_TOLERANCE``.
#:
#: **Warum zwei Wege.** Die Zeilen nach einer Umbenennung sind fast, aber
#: nicht ganz gleich. Meist stimmt der Kurs auf den Cent, der Umsatz nicht
#: (HRS/LHX bis 2008 um ~5 %, BLL/BALL um ~25 %). Manchmal ist es umgekehrt:
#: YHOO/AABA tragen bis 2002 denselben Umsatz bei halbem Kurs (ein Code ist
#: dort split-adjustiert), ANTM/ELV 2005 denselben Umsatz bei Cent-Abweichungen.
#:
#: **Warum keine weichere Kursgrenze.** Kurs ±0,5 % bei Umsatz ±10 % trifft
#: Gattungen mit fast gleichem Kurs (GOOG/GOOGL 2023: 0,4 % Abstand bei
#: ähnlichem Umsatz). Gemessen am Lake (2026-12-21) über 19 Gattungspaare
#: (GOOG/GOOGL ab 2014, BRK-A/B, FOX/FOXA, NWS/NWSA, LEN/LEN-B, BF-A/B,
#: UA/UAA, DISCA/K, LBTYA/K, Z/ZG, …): mit dieser Regel erreicht **keines**
#: in irgendeinem Fenster 90 %, während die Umbenennungen es meist tun
#: (CBG/CBRE 27/27 Fenster, HRS/LHX 32/32, WAG/WBA 23/23, ANTM/ELV 41/42).
DUPLICATE_PRICE_TOLERANCE = 0.01
DUPLICATE_VOLUME_TOLERANCE = 0.001
#: Dritter Weg, skaleninvariant: an Tagen, an denen sich beide Kurse bewegen,
#: ändert sich das Umsatzverhältnis zum Vor- oder Folgetag um höchstens 1 % —
#: oder das Kursverhältnis um höchstens 0,1 % bei Umsatzverhältnis ±5 %.
#: Gemessen (2026-12-22) je Rebalance-Fenster: die 19 Gattungspaare erreichen
#: höchstens 33 % solcher Tage (BRK-A/B; GOOG/GOOGL ab der Teilung 2014
#: eingeschlossen), YHOO/AABA (36/36 Fenster) und BK/BNY (54/54) mindestens
#: 90 %.
DUPLICATE_RATIO_TOLERANCE = 0.01
DUPLICATE_RATIO_PRICE_TOLERANCE = 0.001
DUPLICATE_RATIO_VOLUME_LOOSE = 0.05


class ScreenError(ValueError):
    """Fachlicher Fehler beim Screen. Der Router macht daraus 409."""


@dataclass(frozen=True)
class ScreenCriteria:
    """Die Regel. Jedes Feld ist eine Aussage, die im YAML landet.

    Die Reihenfolge der Filter ist Teil der Semantik, nicht Implementierungs-
    detail: ``funnel`` zählt je Stufe die Kandidaten, die *alle vorherigen*
    Stufen bestanden haben. Nur so addieren sich die Zahlen zur Kandidatenzahl.
    """

    as_of: date
    lookback_days: int = DEFAULT_LOOKBACK_DAYS
    min_dollar_volume: float = 5_000_000.0
    min_price: float = 5.0
    min_coverage: float = DEFAULT_MIN_COVERAGE
    top_n: int | None = None
    #: Erster Rang, der genommen wird. ``1`` ist die Spitze; ``51`` mit
    #: ``top_n=500`` ergibt die Ränge 51–550.
    #:
    #: **Wozu ein Rangband.** Die liquidesten Papiere sind auch die, in denen
    #: Indexfonds handeln: Aufnahme in einen grossen Index erzeugt mechanische
    #: Nachfrage, Ausschluss spiegelbildlich Zwangsverkäufe. Wer diesem
    #: Rauschen ausweichen will, verschiebt das Band nach unten statt die
    #: Auswahl zu verkleinern — liquide genug für vernünftige Kosten, aber
    #: ausserhalb der Zone, in der die Ströme am dicksten sind.
    rank_from: int = 1
    #: Leer = alle Börsen des Feeds. Sonst z.B. ``("NYSE", "NASDAQ")``.
    exchanges: tuple[str, ...] = ()
    #: Erlaubte Ticker, aus einer Quelle **ausserhalb** des Kursfeeds — in der
    #: Praxis der Instrumentenkatalog: US-Börse, Währung USD, Wertpapierart
    #: Stammaktie. ``None`` heisst: keine Einschränkung.
    #:
    #: **Warum die Liste hereingereicht wird statt hier gebaut.** Der Katalog
    #: liegt in Postgres, dieses Modul kennt nur den Lake. Die Trennung ist
    #: keine Formalie: der Screen bleibt eine reine Funktion über Kursdaten und
    #: damit ohne Datenbank testbar. Wer filtert, entscheidet der Aufrufer.
    #:
    #: **Und warum das nötig ist.** Im Kursfeed steht bei *jeder* Zeile
    #: ``exchange_short_name = 'US'`` — fremdgelistete Titel in Fremdwährung
    #: (`HSBA` in Pence, `SBER` in Rubel), Warrants, die das Volumen der
    #: Stammaktie erben (`BAC-WS-A` trägt exakt BACs Stückzahl), und recycelte
    #: Codes sind dort nicht unterscheidbar. Am 2026-09-01 waren im Median 4 %
    #: jedes Korbs solche Fremdkörper (#297).
    allowed_codes: frozenset[str] | None = None
    #: Höchstanteil eines einzelnen Papiers am Median-Dollarvolumen des ganzen
    #: Querschnitts. ``None`` schaltet die Prüfung ab.
    #:
    #: **Warum es diese Grenze gibt.** Am 2026-09-02 über drei Stichtage
    #: gemessen, jeweils der Spitzenreiter nach Dollarvolumen::
    #:
    #:     2000-01-03   VEXPQ   2.539 Mrd $   89,9 % des Querschnitts
    #:     2010-01-04   IBTD      379 Mrd $   62,8 %
    #:     2020-01-02   IBTD      374 Mrd $   50,2 %
    #:
    #: Ein Papier kann nicht neun Zehntel des Marktumsatzes tragen.
    #:
    #: **Warum der Wert nicht geraten ist.** Der Maßstab ist SPY, das
    #: liquideste Papier überhaupt: 2,15 % (2000), 2,15 % (2010), 1,88 %
    #: (2020). Die Grenze liegt bei ``MAX_VOLUME_SHARE`` und damit um Faktor
    #: 2,3 darüber — kein real handelbares Papier stösst daran an, und die
    #: Ausreisser liegen eine Grössenordnung darüber, nicht knapp daneben.
    #:
    #: **Dies ist ein Netz, keine Lösung — und das gehört hierher, damit
    #: niemand die Grenze für eine hält.** Gemessen am 2026-09-02 nimmt sie je
    #: Stichtag **genau ein** Papier heraus. Danach stehen immer noch `HSBA`,
    #: `SBER`, `CELSIA`, `ISA` vor AAPL und GOOG (2010), `LDG`, `VPI`, `HVN`
    #: vor AAPL und AMZN (2020). Dahinter liegen zwei Ursachen, die beide
    #: eigene Arbeit sind:
    #:
    #: 1. **Fremdwährung.** Der US-Bulk führt fremdgelistete Titel in ihrer
    #:    Heimatwährung, der Screen rechnet sie als Dollar. Belegt an `HSBA`:
    #:    689,50 im Jahr 2010 — HSBC in London, in Pence. Der Katalog kann es
    #:    nicht auffangen, dort trägt jede der 116.688 Zeilen ``USD``
    #:    (#297 Punkt 2, bis heute offen).
    #: 2. **Der Screen kennt keine Segmente.** ``_aggregat`` gruppiert nach
    #:    ``code``, während Schicht 2 längst weiss, dass ein Kürzel mehreren
    #:    Papieren gehören kann. `LDG` hat zwei Segmente — Longs Drug Stores
    #:    (1997–2008, von CVS gekauft) und ab 2015 ein fremdes Papier. Ein
    #:    Screen zum 2020 rechnet mit dessen Kursen und trägt den Namen der
    #:    toten Firma. Dieselbe Falle wie BBBY (ADR-013), eine Ebene höher.
    max_volume_share: float | None = MAX_VOLUME_SHARE
    #: **v3 (#402): eine Zeitreihe zählt nur einmal.** Nach einer Umbenennung
    #: stehen alter und neuer Code in Schicht 1 mit identischen Zeilen
    #: nebeneinander, und ohne diese Stufe wählt der Screen dieselbe Firma
    #: zweimal (ANTM + ELV in 41 Perioden von ``us_top500_liquid_v2``).
    #: Aus jeder Gruppe gleicher Reihen bleibt ein Code, **vor** dem Rang —
    #: der freie Platz geht an den nächstliquiden Titel.
    #:
    #: Erkannt wird über die Kurszeilen, nicht über die Identität: die Karte
    #: (Schicht 2) segmentiert je Code und kennt keine Verbindung zwischen
    #: zwei Codes, und im Katalog fehlt dem alten Code meist die ISIN (ANTM,
    #: WAG, ERTS, KRFT, ISIS: alle ``NULL``). Deshalb die strenge Form, siehe
    #: ``DUPLICATE_MIN_SHARE``. Aus ``False`` folgt exakt das Verhalten von v2.
    dedupe_series: bool = False
    #: Letzter Kurstag je Code laut Karte — nur für ``dedupe_series``, und dort
    #: nur für die Frage, **welcher** Name einer Doppelgruppe bleibt. Behalten
    #: wird der Code, dessen Reihe am **längsten weiterläuft** (ELV statt
    #: ANTM). Die **Auswahl** hängt davon nicht ab, die Kurse beider Codes
    #: sind gleich; es ist eine Namenswahl, kein Blick in die Zukunft der
    #: Auswahl. Ohne Angabe gewinnt der alphabetisch erste Code.
    series_last: Mapping[str, date] | None = field(default=None, compare=False, repr=False)
    #: **v3 (#401): ein gültiger Kurs in den letzten N Sessions vor dem
    #: Stichtag.** ``min_coverage`` zählt nur Tage im Fenster und liess
    #: Papiere durch, deren letzter Handelstag 1–14 Sessions vor dem Stichtag
    #: lag (AMMD, AOL, BLD, …). In ihrer Periode waren sie nicht mehr
    #: kaufbar. ``None`` schaltet die Prüfung ab (Verhalten von v2).
    max_stale_sessions: int | None = None

    # --- v4 (docs/messungen/universum_v4_2026-12-22.md) ----------------------
    # Alle Stufen sind per Vorgabe aus; aus ihnen folgt dann exakt das
    # Verhalten von v2 und v3.
    #: **Kurs und Umsatz des Tages statt des Feeds.** Rang und Schwelle nehmen
    #: ``rohwerte.kennzahl`` statt ``least(close, adjusted_close) * volume``.
    #: Das hebt den Nachteil der Dividendenzahler auf (#319), rechnet
    #: nachgewiesene Zusammenlegungen zurück (Citigroup, AIG, GE) und erkennt
    #: hochgerechnete Kurse am Preisraster (``BPURQ``, ``HOFF``). Der
    #: Mindestpreis gilt dann für den **zurückgerechneten** Kurs.
    true_turnover: bool = False
    #: Splits je Code für ``true_turnover``. Ohne Angabe liest ``screen`` den
    #: Split-Feed und die Nachweistabelle selbst.
    splits: Mapping[str, rohwerte.Splits] | None = field(
        default=None, compare=False, repr=False
    )
    #: **Handelslücken.** So viele Sessions darf ein Papier im Rückblick
    #: ``gap_lookback_days`` mitten in liquidem Handel fehlen. Eine US-Aktie
    #: fehlt nie, ein fremdgelistetes Papier an jedem Feiertag seiner Heimat.
    #: ``None`` schaltet die Prüfung ab.
    max_liquid_gaps: int | None = None
    gap_lookback_days: int = 504
    #: **Segmente statt „genau ein Papier je Kürzel".** Mit der Karte (Code →
    #: Zeiträume) ist ein wiederverwendetes Kürzel zulässig, wenn alle seine
    #: Zeilen im Fenster in **einem** Segment liegen. Ohne sie musste der
    #: Aufrufer solche Kürzel ganz streichen, und mit ihnen Merrill Lynch.
    segments: Mapping[str, tuple[tuple[date, date], ...]] | None = field(
        default=None, compare=False, repr=False
    )
    #: Von Hand belegte Ausschlüsse mit Zeitraum, für das, was keine Regel
    #: sieht (der Goldpreis unter ``GC``).
    exclusions: tuple[rohwerte.Ausschluss, ...] = ()
    #: Woher ``exclusions`` stammen; steht so im YAML.
    exclusions_source: str | None = None
    #: Ob ``allowed_codes`` auch Papiere enthält, die der Katalog **heute**
    #: außerbörslich führt (``mit_otc_von_heute``). Reine Auskunft fürs YAML,
    #: gefiltert hat der Aufrufer.
    include_otc_today: bool = False

    def __post_init__(self) -> None:
        if self.lookback_days < 1:
            raise ScreenError("lookback_days muss mindestens 1 sein.")
        if not 0.0 <= self.min_coverage <= 1.0:
            raise ScreenError("min_coverage ist ein Anteil zwischen 0 und 1.")
        if self.max_volume_share is not None and not 0.0 < self.max_volume_share <= 1.0:
            raise ScreenError(
                "max_volume_share ist ein Anteil zwischen 0 (exklusiv) und 1 — "
                "`None` schaltet die Prüfung ab."
            )
        if self.min_dollar_volume < MIN_SUPPORTED_DOLLAR_VOLUME:
            raise ScreenError(
                f"Liquiditätsschwelle {self.min_dollar_volume:,.0f} $ liegt unter "
                f"{MIN_SUPPORTED_DOLLAR_VOLUME:,.0f} $. Darunter lässt sich der "
                "Handel nicht mehr mit einer festen bps-Zahl bepreisen — eine "
                "Market-Order nahe dem Close bewegt dort den Kurs selbst. Setz "
                "die Schwelle höher, statt Kosten zu erfinden."
            )
        if self.top_n is not None and self.top_n < 1:
            raise ScreenError("top_n muss mindestens 1 sein, oder None für alle.")
        if self.rank_from < 1:
            raise ScreenError("rank_from ist ein Rang und beginnt bei 1, nicht bei 0.")
        if self.max_stale_sessions is not None and self.max_stale_sessions < 1:
            raise ScreenError(
                "max_stale_sessions muss mindestens 1 sein (1 = Kurs am letzten "
                "Querschnitt vor dem Stichtag), oder None für keine Prüfung."
            )
        if self.max_liquid_gaps is not None and self.max_liquid_gaps < 0:
            raise ScreenError("max_liquid_gaps ist eine Anzahl, oder None für keine Prüfung.")
        if self.gap_lookback_days < self.lookback_days:
            raise ScreenError("gap_lookback_days darf nicht kürzer sein als lookback_days.")

    def as_dict(self) -> dict[str, object]:
        """Die Regel als YAML-fähige Abbildung — die Reproduzierbarkeitszusage."""
        regel: dict[str, object] = {
            "as_of": self.as_of.isoformat(),
            "lookback_days": self.lookback_days,
            "min_dollar_volume": float(self.min_dollar_volume),
            "min_price": float(self.min_price),
            "min_coverage": float(self.min_coverage),
            "top_n": self.top_n,
            "rank_from": self.rank_from,
            "exchanges": list(self.exchanges),
            # Die Liste selbst kann Tausende Einträge haben — ins YAML gehört
            # die Tatsache, dass gefiltert wurde, nicht ihr Inhalt.
            "catalog_filtered": self.allowed_codes is not None,
        }
        # Nur wenn gesetzt: die Regel von v2 muss byte-gleich bleiben, und
        # ihre YAML kennt diese Schlüssel nicht.
        if self.dedupe_series:
            regel["dedupe_series"] = True
        if self.max_stale_sessions is not None:
            regel["max_stale_sessions"] = self.max_stale_sessions
        if self.true_turnover:
            regel["true_turnover"] = True
        if self.max_volume_share != MAX_VOLUME_SHARE:
            regel["max_volume_share"] = self.max_volume_share
        if self.max_liquid_gaps is not None:
            regel["max_liquid_gaps"] = self.max_liquid_gaps
            regel["gap_lookback_days"] = self.gap_lookback_days
        if self.segments is not None:
            regel["segment_window"] = True
        if self.include_otc_today:
            regel["include_otc_today"] = True
        if self.exclusions:
            regel["exclusions"] = self.exclusions_source or f"{len(self.exclusions)} von Hand"
        return regel


@dataclass(frozen=True)
class Survivorship:
    """Der **Beleg**, nicht die Behauptung.

    ``delisted_included`` steht in jedem Universe-YAML. Für handverlesene
    Listen ist es eine Zusage, die niemand prüft. Für einen Regel-Schnappschuss
    ist es messbar: wie viele der ausgewählten Papiere hören im Lake *vor
    dessen Ende* auf zu handeln? Papiere, die ein Screener von heute nie
    gefunden hätte.

    **Das ist kein Look-ahead.** Die Zahl beschreibt das Universum, sie wählt
    nicht aus — die Auswahl war zum Stichtag abgeschlossen, bevor hier auch nur
    eine Zeile gelesen wurde. Wer sie als Signal benutzt, hat allerdings
    Wissen aus der Zukunft: deshalb wandert die *Anzahl* ins YAML, aber nicht
    die Liste der Todeszeitpunkte.
    """

    n_selected: int
    n_delisted: int
    lake_last: date | None
    #: Eine Handvoll Beispiele für die Anzeige — bewusst ohne Datum.
    examples: tuple[str, ...] = ()

    @property
    def includes_delisted(self) -> bool:
        return self.n_delisted > 0

    @property
    def share(self) -> float:
        return self.n_delisted / self.n_selected if self.n_selected else 0.0

    def note(self) -> str:
        if not self.n_selected:
            return "Kein Papier ausgewählt — nichts zu belegen."
        if not self.n_delisted:
            return (
                "Kein ausgewähltes Papier endet vor dem Lake-Ende. Entweder ist "
                "der Stichtag zu nah an heute, oder der Lake reicht nicht weit "
                "genug — in beiden Fällen ist dieses Universum survivor-lastig."
            )
        return (
            f"{self.n_delisted} von {self.n_selected} Papieren "
            f"({self.share:.1%}) handeln nach dem Stichtag nicht mehr bis zum "
            "Lake-Ende. Genau diese hätte eine heute geschriebene Liste nicht "
            "enthalten."
        )


@dataclass(frozen=True)
class ScreenResult:
    """Was die Regel zum Stichtag ergab — samt Weg dorthin."""

    criteria: ScreenCriteria
    window_start: date
    window_end: date
    n_window_days: int
    #: Eine Zeile je zulässigem Papier, nach Dollarvolumen absteigend.
    rows: pd.DataFrame
    #: Stufenname → wie viele Kandidaten dort ausschieden. Reihenfolge = Ablauf.
    funnel: dict[str, int] = field(default_factory=dict)
    survivorship: Survivorship = field(
        default_factory=lambda: Survivorship(0, 0, None)
    )
    #: Doppelte Reihen, die gestrichen wurden: ``(behalten, gestrichen)`` je
    #: Paar. Leer, solange ``dedupe_series`` aus ist.
    duplicates: tuple[tuple[str, str], ...] = ()
    #: Papiere ohne Kurs in den letzten ``max_stale_sessions`` Sessions.
    stale: tuple[str, ...] = ()
    #: v4: Code → Grund, für alles, was eine der v4-Stufen gestrichen hat.
    rejected: dict[str, str] = field(default_factory=dict)

    @property
    def symbols(self) -> list[str]:
        return [str(c) for c in self.rows["code"]] if not self.rows.empty else []

    @property
    def n_selected(self) -> int:
        return int(len(self.rows))

    @property
    def liquidity_floor(self) -> float:
        """Das **kleinste** Dollarvolumen unter den Ausgewählten.

        Nicht die konfigurierte Schwelle: bei aktivem ``top_n`` liegt der
        tatsächliche Boden oft weit darüber. Er bestimmt die Kostenklasse,
        also muss er gemessen sein.
        """
        if self.rows.empty:
            return 0.0
        return float(self.rows["dollar_volume"].min())


def _fenster(as_of: date, lookback_days: int, alle: list[date] | None = None) -> list[date]:
    """Die Handelstage des Rückblickfensters — **nie über den Stichtag hinaus**.

    Die einzige Stelle, an der die Point-in-time-Garantie hängt. Sie ist
    absichtlich klein und langweilig: eine Garantie, die über drei Funktionen
    verteilt ist, hält irgendwann eine davon nicht mehr ein.

    ``alle`` ist die Tagesliste, falls der Aufrufer sie schon hat
    (``reconstitute`` ruft den Screen zwanzigmal — zwanzig LIST-Operationen
    über denselben Präfix für dieselbe Antwort wären auf R2 die teuerste
    Zeile der Funktion). Der Filter darunter bleibt derselbe: **nicht** die
    Liste ist die Garantie, sondern der Vergleich mit dem Stichtag.
    """
    if alle is None:
        alle = storage.list_day_partitions(US_EQUITY_PREFIX)
    bis_stichtag = [d for d in alle if d <= as_of]
    return bis_stichtag[-lookback_days:]


def _aggregat(tage: list[date]) -> pd.DataFrame:
    """Je (code, exchange) über das Fenster: Median-Dollarvolumen, letzter Kurs.

    Ein DuckDB-Durchlauf über die Fenster-Partitionen. Das Ergebnis ist klein
    (Größenordnung 10^4 Zeilen), deshalb passiert das Filtern danach in pandas
    — dort ist der Trichter drei Zeilen statt einer verschachtelten Query.

    **Das Dollarvolumen ist die *kleinere* zweier Schätzungen — bewusst.** Im
    EODHD-Bulk stehen Kurs und Volumen auf **verschiedenen Zeitbasen**:
    ``close`` ist roh und zeitgenau, ``volume`` ist auf die **heutige**
    Stückzahl split-adjustiert. Bewiesen am Split-Tag: AAPLs 2:1-Split am
    2005-02-28 halbiert ``close`` (88,99 → 44,86), lässt ``volume`` aber
    ohne Sprung durchlaufen — bei rohem Volumen müsste es sich verdoppeln.

    ``close * volume`` multipliziert damit einen Kurs von 2005 mit einer
    Stückzahl in Aktien von 2026. Der Fehler ist der kumulierte Split-Faktor:
    AAPL kam im Screen zum 2012-06-29 auf 246 Mrd. $ Tagesumsatz (real ~8),
    GOOG auf 59 Mrd. $ (real ~1,5) — beide verdrängten damit die echten
    liquiden Titel aus jedem Top-N.

    Mit ``S`` = kumulierter Split-Faktor nach dem Tag und ``D`` = kumulierter
    Dividendenfaktor gilt ``volume = volume_wahr * S`` sowie
    ``adjusted_close = close / (S * D)``, und damit::

        close          * volume  =  DV_wahr * S      (S kann > oder < 1 sein)
        adjusted_close * volume  =  DV_wahr / D      (D >= 1, immer)

    Die zweite Zeile ist eine **garantierte Untergrenze**: Dividenden sind nie
    negativ, also ist ``D >= 1``. Sie allein zu nehmen ginge aber schief, wo
    ``adjusted_close`` selbst Müll ist — nach einer Insolvenz mit gelöschtem
    Eigenkapital liefert EODHD Fantasiewerte (WFT am 2012-06-29: ``close``
    12,63 $, ``adjusted_close`` 18.198 $, macht 204 Mrd. $ Tagesumsatz bei
    real ~140 Mio.). Umgekehrt ist ``close * volume`` genau dort gesund und
    bei den Split-Fällen kaputt.

    Die beiden Fehlerfälle überschneiden sich nicht, deshalb ``least(…)``:
    im gesunden Fall ist das Ergebnis die Untergrenze ``DV_wahr / D``, im
    Müllfall fängt es die jeweils andere Schätzung ab. Gemessen am 2012-06-29
    trifft das jeden geprüften Fall — AAPL 7,4 Mrd., GOOG 1,4, SPY 22,7,
    IWM 4,7, MSFT 1,3, WFT 0,14.

    **Die Richtung des Restfehlers ist die sichere.** Was bleibt, ist eine
    Unterschätzung (bei Dividendenzahlern um ``D``, KO 2012 ~1,5). Für eine
    Liquiditätsschwelle ist das das richtige Vorzeichen: wer die Hürde
    trotzdem nimmt, hat sie wirklich genommen. Dieselbe Abwägung wie bei der
    Kostenklasse in ``universe_export`` — zu teuer gerechnet verwirft eine
    gute Strategie, zu billig gerechnet gibt eine schlechte frei. Der exakte
    Wert bräuchte Dividenden über das Lake-Ende hinaus, die es nicht gibt
    (#296).

    ``last_close`` bleibt der **rohe** Kurs: der Preisfilter fragt, was das
    Papier am Stichtag kostete, nicht was es totalrenditebereinigt wert wäre.
    """
    if not tage:
        return pd.DataFrame(
            columns=[
                "code",
                "exchange",
                "n_days",
                "dollar_volume",
                "last_close",
                "roh_volume",
                "first_date",
                "last_date",
            ]
        )

    pfade = [
        storage.cache_path(f"{US_EQUITY_PREFIX}/date={t.isoformat()}/*.parquet")
        for t in tage
    ]
    platzhalter = ",".join(["?"] * len(pfade))
    sql = f"""
        SELECT
            code,
            -- Gruppiert wird über den Code allein, weil ein Universum
            -- Ticker führt: derselbe Code zweimal wäre ein doppeltes Gewicht
            -- auf einem Papier. `max` statt `any_value`, damit ein Code auf
            -- zwei Handelsplätzen deterministisch dieselbe Zeile ergibt.
            max(exchange_short_name)            AS exchange,
            COUNT(*)                            AS n_days,
            median(least(close * volume,
                         adjusted_close * volume)) AS dollar_volume,
            arg_max(close, date)                AS last_close,
            -- Obergrenze des Umsatzes und Beginn der Reihe, nur für v4.
            median(close * volume)              AS roh_volume,
            min(date)                           AS first_date,
            -- Für `max_stale_sessions` (v3). Dieselbe Gültigkeit wie oben:
            -- ein Tag mit Sentinel-Kurs ist kein Handelstag.
            max(date)                           AS last_date
        FROM read_parquet([{platzhalter}], union_by_name=true)
        WHERE close IS NOT NULL AND volume IS NOT NULL AND close > 0
          AND adjusted_close IS NOT NULL AND adjusted_close > 0
          AND close != ? AND adjusted_close != ?
        GROUP BY code
    """
    con = storage._duckdb_conn()
    try:
        return con.execute(
            sql, [*pfade, _EODHD_NULL_PRICE_SENTINEL, _EODHD_NULL_PRICE_SENTINEL]
        ).df()
    except Exception as exc:
        raise ScreenError(
            f"Querschnitte für {tage[0]}..{tage[-1]} nicht lesbar: {exc}"
        ) from exc
    finally:
        con.close()


def _fenster_zeilen(tage: list[date], codes: list[str], spalten: str) -> pd.DataFrame:
    """Rohzeilen weniger Papiere mit gültigem Schlusskurs."""
    pfade = [
        storage.cache_path(f"{US_EQUITY_PREFIX}/date={t.isoformat()}/*.parquet")
        for t in tage
    ]
    platzhalter = ",".join(["?"] * len(pfade))
    con = storage._duckdb_conn()
    try:
        con.register("gesucht", pd.DataFrame({"code": codes}))
        return con.execute(
            f"""
            SELECT code, CAST(date AS TIMESTAMP) AS date, {spalten}
            FROM read_parquet([{platzhalter}], union_by_name=true)
            JOIN gesucht USING (code)
            WHERE close IS NOT NULL AND volume IS NOT NULL AND close > 0
              AND close != ?
            """,
            [*pfade, _EODHD_NULL_PRICE_SENTINEL],
        ).df()
    except Exception as exc:
        raise ScreenError(f"Zeilen für {tage[0]}..{tage[-1]} nicht lesbar: {exc}") from exc
    finally:
        con.close()


#: ``true_turnover`` hebt einen Umsatz höchstens um den nachgewiesenen
#: Zusammenlegungsfaktor. Papiere unter diesem Bruchteil der Schwelle werden
#: nicht gerechnet: sie bräuchten einen Faktor über 100.
_VORAUSWAHL = 0.01


def _rohwerte_anwenden(
    agg: pd.DataFrame,
    tage: list[date],
    criteria: ScreenCriteria,
    abgelehnt: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """``dollar_volume`` und ``last_close`` durch die Werte des Tages ersetzen."""
    stufen: dict[str, int] = {}
    vorher = len(agg)
    agg = agg[agg["roh_volume"] >= _VORAUSWAHL * criteria.min_dollar_volume].copy()
    stufen["Umsatz weit unter der Schwelle"] = vorher - len(agg)
    if agg.empty:
        return agg, stufen
    codes = [str(c) for c in agg["code"]]
    splits = criteria.splits if criteria.splits is not None else splits_laden(codes)
    zeilen = _fenster_zeilen(tage, codes, "close, adjusted_close, volume")
    # Dieselbe Gültigkeit wie in `_aggregat`.
    adj = zeilen["adjusted_close"]
    zeilen = zeilen[(adj > 0) & (adj != _EODHD_NULL_PRICE_SENTINEL)].sort_values(
        ["code", "date"]
    )
    kurs: dict[str, float] = {}
    umsatz: dict[str, float] = {}
    for code, g in zeilen.groupby("code", sort=False):
        k = rohwerte.kennzahl(
            g["date"].to_numpy("datetime64[ns]"),
            g["close"].to_numpy(float),
            g["adjusted_close"].to_numpy(float),
            g["volume"].to_numpy(float),
            splits=splits.get(str(code), rohwerte.KEINE_SPLITS),
            min_price=criteria.min_price,
        )
        kurs[str(code)], umsatz[str(code)] = k.kurs, k.umsatz
        if k.kurs < criteria.min_price:
            abgelehnt[str(code)] = (
                f"wahrer Kurs unter {criteria.min_price:g} $"
                if np.isinf(k.rasterfaktor)
                else f"wahrer Kurs {k.kurs:.2f} $ (Raster {k.rasterfaktor:g})"
            )
    namen = agg["code"].astype(str)
    agg["last_close"] = namen.map(kurs)
    agg["dollar_volume"] = namen.map(umsatz)
    vorher = len(agg)
    agg = agg[agg["last_close"] >= criteria.min_price]
    stufen[f"zurückgerechneter Kurs unter {criteria.min_price:g} $"] = vorher - len(agg)
    return agg, stufen


#: Je Zusammenlegung des Feeds, ob die Stückzahl davor mitgerechnet wurde.
#: Gemessen von ``scripts/messe_split_stueckzahl.py``.
STUECKZAHL_NACHWEIS = (
    Path(__file__).resolve().parent.parent
    / "config"
    / "data_sources"
    / "split_stueckzahl.csv"
)


def splits_laden(codes: list[str] | None = None) -> dict[str, rohwerte.Splits]:
    """Split-Feed und Nachweistabelle als ``rohwerte.Splits`` je Code.

    Der Feed reicht über den Stichtag hinaus. Warum das hier richtig ist,
    steht in ``quantrace.rohwerte``.
    """
    from quantrace.bulk_read import _konsolidierte_tage, _read_actions
    from quantrace.instruments import US_SPLITS_PREFIX
    from quantrace.providers.eodhd import parse_split_ratio

    if not codes:
        return {}
    tage = storage.list_day_partitions(US_SPLITS_PREFIX)
    # Die Zusammenfassung endet oft ein paar Tage vor dem Feed. In einem Stück
    # gelesen fiele der Leser dann auf Tausende Einzelabrufe zurück.
    bis = max(_konsolidierte_tage(US_SPLITS_PREFIX) or tage[-1:], default=None)
    gesucht = sorted(set(codes))
    stuecke = [
        _read_actions(US_SPLITS_PREFIX, gesucht, teil[0], teil[-1])
        for teil in ([t for t in tage if t <= bis], [t for t in tage if t > bis])
        if teil
    ]
    roh = pd.concat(stuecke, ignore_index=True) if stuecke else pd.DataFrame()
    if any("split" not in s.columns for s in stuecke):
        roh = pd.DataFrame()
    # Der Leser meldet einen unlesbaren Feed nur im Log und gibt einen Rahmen
    # **ohne Spalten** zurück. Hier wäre das eine andere Auswahl, die gesund
    # aussieht: am 2026-12-22 lief so ein ganzer Probelauf ohne Splits.
    if "split" not in roh.columns:
        raise ScreenError("Der Split-Feed ist nicht lesbar oder leer, true_turnover braucht ihn.")
    if roh.empty:
        return {}
    df = pd.DataFrame(
        {
            "code": roh["code"].astype(str),
            "date": pd.to_datetime(roh["date"]).dt.normalize(),
            "faktor": pd.to_numeric(roh["split"].map(parse_split_ratio), errors="coerce"),
        }
    )
    df = df[np.isfinite(df["faktor"]) & (df["faktor"] > 0) & (df["faktor"] != 1)]
    df = df.drop_duplicates(["code", "date"]).sort_values(["code", "date"])
    nachweis: dict[tuple[str, str], str] = {}
    if STUECKZAHL_NACHWEIS.exists():
        n = pd.read_csv(STUECKZAHL_NACHWEIS, comment="#", keep_default_na=False)
        nachweis = {
            (str(c), str(d)): str(m)
            for c, d, m in zip(n["code"], n["date"], n["modus"], strict=True)
        }
    return {
        str(code): rohwerte.Splits(
            tage=g["date"].to_numpy("datetime64[ns]"),
            faktoren=g["faktor"].to_numpy(float),
            nachweis=tuple(
                nachweis.get((str(code), d.date().isoformat())) for d in g["date"]
            ),
        )
        for code, g in df.groupby("code")
    }


#: Fünf Buchstaben mit F oder Y am Ende: die FINRA-Schreibweise für
#: ausländische Aktien und ADRs im Freiverkehr (``NSRGY``, ``BYDDF``).
_AUSLAND_OTC = re.compile(r"[A-Z]{4}[FY]")


def mit_otc_von_heute(regulaer: frozenset[str], alle: frozenset[str]) -> frozenset[str]:
    """Die Börsenfrage ohne den Blick auf den Handelsplatz von heute.

    Der Katalog kennt je Papier nur den **letzten** Handelsplatz. Wer an der
    NYSE groß war und später im Freiverkehr endete, fällt durch den
    Börsenfilter, und zwar rückwirkend für alle Jahre: Wyeth, BellSouth,
    Washington Mutual, SVB. Das ist Survivorship-Bias durch die Hintertür.

    ``alle`` ist die Katalogauskunft ohne Börsenfilter. Heraus bleiben daraus
    die Kürzel, deren Form ein ausländisches Papier im Freiverkehr anzeigt.
    """
    return regulaer | {c for c in alle if not _AUSLAND_OTC.fullmatch(c)}


#: Von Hand belegte Ausschlüsse für ``ScreenCriteria.exclusions``.
AUSSCHLUSSLISTE = "config/data_sources/universum_ausschluss.yaml"


def zusatzregeln(regel: Mapping[str, Any]) -> dict[str, Any]:
    """Die v4-Schlüssel einer YAML-Regel als Argumente für ``ScreenCriteria``.

    Fehlt ein Schlüssel, bleibt die Stufe aus. Liest Karte und Ausschlussliste
    nur, wenn die Regel sie verlangt.
    """
    out: dict[str, Any] = {}
    if regel.get("true_turnover"):
        out["true_turnover"] = True
        # Der Nenner der Anteilsgrenze zählt hier nur zulässige US-Aktien mit
        # echtem Umsatz und ist deshalb kleiner. An der alten 5-%-Grenze fielen
        # AAPL (8,4 % am 2013-01-03), TSLA und NVDA (10,4 % am 2024-07-03).
        out["max_volume_share"] = regel.get("max_volume_share") or MAX_VOLUME_SHARE_V4
    if regel.get("max_liquid_gaps") is not None:
        out["max_liquid_gaps"] = int(regel["max_liquid_gaps"])
        if regel.get("gap_lookback_days"):
            out["gap_lookback_days"] = int(regel["gap_lookback_days"])
    if regel.get("segment_window"):
        segmente = segmente_laden()
        if not segmente:
            raise ScreenError("segment_window braucht die Karte (Schicht 2), sie ist leer.")
        out["segments"] = segmente
    if regel.get("include_otc_today"):
        out["include_otc_today"] = True
    if regel.get("exclusions"):
        import yaml

        pfad = Path(__file__).resolve().parent.parent / AUSSCHLUSSLISTE
        try:
            liste = rohwerte.ausschluesse_lesen(yaml.safe_load(pfad.read_text("utf-8")) or {})
        except (OSError, ValueError) as exc:
            raise ScreenError(f"Ausschlussliste nicht lesbar: {exc}") from exc
        out["exclusions"] = liste
        out["exclusions_source"] = AUSSCHLUSSLISTE
    return out


def segmente_laden() -> dict[str, tuple[tuple[date, date], ...]]:
    """Zeiträume je Kürzel aus der Karte (Schicht 2), für ``segments``.

    Die Karte beginnt am ``resolve.lake_start()``, Schicht 1 reicht weiter
    zurück. Ein Segment, das dort beginnt, gilt deshalb als nach links offen;
    sonst fiele am ersten Stichtag jedes Papier durch.
    """
    from quantrace import resolve

    df = resolve.read_manifest()
    if df.empty:
        return {}
    erst = pd.to_datetime(df["first"]).dt.date
    letzt = pd.to_datetime(df["last"]).dt.date
    anfang = min(erst)
    out: dict[str, list[tuple[date, date]]] = {}
    for c, a, b in zip(df["code"].astype(str).str.upper(), erst, letzt, strict=True):
        out.setdefault(c, []).append((date.min if a == anfang else a, b))
    return {c: tuple(sorted(v)) for c, v in out.items()}


def _segment_wechsel(
    agg: pd.DataFrame, segmente: Mapping[str, tuple[tuple[date, date], ...]]
) -> list[str]:
    """Codes, deren Fensterzeilen nicht in genau einem Segment liegen.

    Codes ohne Karte fallen mit heraus: ohne Segment fände der Backtest für
    sie keine Kurse.
    """
    erst = pd.to_datetime(agg["first_date"]).dt.date
    letzt = pd.to_datetime(agg["last_date"]).dt.date
    return [
        str(c)
        for c, a, b in zip(agg["code"], erst, letzt, strict=True)
        if not any(von <= a and b <= bis for von, bis in segmente.get(str(c).upper(), ()))
    ]


def _umsatz_je_tag(tage: list[date], codes: list[str]) -> pd.DataFrame:
    """Session × Code: ``close * volume``, ``NaN`` ohne Zeile."""
    if not codes:
        return pd.DataFrame()
    z = _fenster_zeilen(tage, codes, "close * volume AS umsatz")
    return z.pivot_table(index="date", columns="code", values="umsatz", aggfunc="max").reindex(
        pd.DatetimeIndex(tage)
    )


def _gleiche_zeilen(tage: list[date], codes: list[str]) -> pd.DataFrame:
    """Je Code-Paar: an wie vielen Fenstertagen sind die Zeilen gleich?

    „Gleich" im Sinn von ``DUPLICATE_PRICE_TOLERANCE`` und
    ``DUPLICATE_VOLUME_TOLERANCE``. Gelesen wird dieselbe Menge gültiger
    Zeilen wie in ``_aggregat``, damit ``n_days`` dort der passende Nenner
    ist. Nur die übergebenen Codes nehmen teil (die zulässigen nach allen
    Filtern), das sind ~1.500 Codes × 60 Tage ≈ 90.000 Zeilen.

    **Zwei Schritte, damit der Vergleich klein bleibt.** Jedes Paar an jedem
    Tag zu vergleichen wären rund 70 Mio. Zeilenpaare; als SQL-Join lief das
    am 2026-12-21 in DuckDBs Speichergrenze. Zuerst deshalb Kandidaten über
    Gleichheit — gleicher Tag und gleicher Kurs auf den Cent oder gleiche
    Stückzahl auf Tausend gerundet —, dann die genaue Prüfung nur für Paare
    mit mindestens ``DUPLICATE_MIN_DAYS`` Treffern.
    """
    leer = pd.DataFrame(columns=["a", "b", "gleich"])
    if not tage or len(codes) < 2:
        return leer
    pfade = [
        storage.cache_path(f"{US_EQUITY_PREFIX}/date={t.isoformat()}/*.parquet")
        for t in tage
    ]
    platzhalter = ",".join(["?"] * len(pfade))
    sql = f"""
        SELECT code, date, close, adjusted_close, volume
        FROM read_parquet([{platzhalter}], union_by_name=true)
        WHERE close IS NOT NULL AND volume IS NOT NULL AND close > 0
          AND adjusted_close IS NOT NULL AND adjusted_close > 0
          AND close != ? AND adjusted_close != ?
    """
    con = storage._duckdb_conn()
    try:
        z = con.execute(
            sql, [*pfade, _EODHD_NULL_PRICE_SENTINEL, _EODHD_NULL_PRICE_SENTINEL]
        ).df()
    except Exception as exc:
        raise ScreenError(
            f"Doppelte Reihen für {tage[0]}..{tage[-1]} nicht prüfbar: {exc}"
        ) from exc
    finally:
        con.close()

    z = z[z["code"].astype(str).isin(set(codes))].copy()
    z["code"] = z["code"].astype(str)
    z = z.sort_values(["code", "date"])
    z["k_close"] = z["close"].round(2)
    z["k_vol"] = z["volume"].round(-3)
    # Skaleninvariant: die Tagesrendite auf 0,1 %. Zwei Codes mit konstantem
    # Kursfaktor (YHOO/AABA 2000: 0,25) haben dieselben Renditen; feiner
    # gerundet trennt sie der halbe Cent des halbierten Kurses.
    z["k_ret"] = (z["close"] / z.groupby("code")["close"].shift() - 1).round(3)

    treffer = []
    for schluessel in ("k_close", "k_vol", "k_ret"):
        teil = z[["code", "date", schluessel]]
        if schluessel != "k_close":
            # Null ist kein Merkmal: viele Papiere haben Tage ohne Bewegung.
            teil = teil[teil[schluessel].notna() & (teil[schluessel] != 0)]
        m = teil.merge(teil, on=["date", schluessel], suffixes=("_a", "_b"))
        treffer.append(m.loc[m["code_a"] < m["code_b"], ["code_a", "code_b"]])
    alle = pd.concat(treffer, ignore_index=True)
    if alle.empty:
        return leer
    zahl = alle.value_counts()
    kandidaten = zahl[zahl >= DUPLICATE_MIN_DAYS].reset_index()[["code_a", "code_b"]]
    if kandidaten.empty:
        return leer

    werte = z[["code", "date", "close", "adjusted_close", "volume"]]
    x = kandidaten.merge(werte.rename(columns={"code": "code_a"}), on="code_a")
    xy = x.merge(
        werte.rename(
            columns={
                "code": "code_b",
                "close": "close_b",
                "adjusted_close": "adjusted_close_b",
                "volume": "volume_b",
            }
        ),
        on=["code_b", "date"],
    )

    def nah(u: pd.Series, v: pd.Series, tol: float) -> pd.Series:
        return (u - v).abs() <= tol * pd.concat([u, v], axis=1).max(axis=1)

    gleich = (xy["close"].round(2) == xy["close_b"].round(2)) | (
        nah(xy["volume"], xy["volume_b"], DUPLICATE_VOLUME_TOLERANCE)
        & (
            nah(xy["close"], xy["close_b"], DUPLICATE_PRICE_TOLERANCE)
            | nah(xy["adjusted_close"], xy["adjusted_close_b"], DUPLICATE_PRICE_TOLERANCE)
        )
    )

    # Dritter Weg (#404, Review), skaleninvariant: das Umsatzverhältnis der
    # beiden Codes bleibt von Tag zu Tag stabil, an Tagen mit Kursbewegung.
    # Fängt konstante Faktoren, die keine absolute Regel sieht: YHOO/AABA
    # 2000–2003 (Kurs ×0,25 bzw. ×0,5, Umsatz gleich), BK/BNY 2002–2003
    # (Umsatz ×1,055), GOOG/GOOGL vor der Gattungsteilung 2014 (bis dahin
    # dieselbe Reihe). Gattungen bleiben getrennt, weil ihre Umsätze
    # unabhängig laufen.
    #
    # Verglichen wird mit dem Vor- **oder** dem Folgetag: ein Split im Fenster
    # kostet dann keinen Tag, ein einzelner Ausreisser einen statt zwei.
    # Das Kursverhältnis wird bewusst **nicht** verlangt — BK/BNY trägt
    # 2002–2003 an jedem vierten Tag einen abweichenden Schlusskurs bei
    # gleichem Umsatz, und mit Kursbedingung käme das Paar nur auf 77–83 %.
    xy = xy.sort_values(["code_a", "code_b", "date"])
    paar = [xy["code_a"], xy["code_b"]]

    def ruhig(q: pd.Series, tol: float) -> pd.Series:
        vor = (q / q.groupby(paar).shift(1) - 1).abs() <= tol
        nach = (q / q.groupby(paar).shift(-1) - 1).abs() <= tol
        return vor | nach

    q_umsatz = xy["volume"] / xy["volume_b"].where(xy["volume_b"] > 0)
    q_kurs = xy["close"] / xy["close_b"]
    # Zwei stillstehende Reihen hätten trivial ein stabiles Verhältnis.
    bewegt = (xy["close"] != xy["close"].groupby(paar).shift()) & (
        xy["close_b"] != xy["close_b"].groupby(paar).shift()
    )
    stabil = bewegt & (
        ruhig(q_umsatz, DUPLICATE_RATIO_TOLERANCE)
        # YHOO/AABA 2002: Kursverhältnis exakt 0,5, Umsatz schwankt um 2–4 %.
        | (
            ruhig(q_kurs, DUPLICATE_RATIO_PRICE_TOLERANCE)
            & ruhig(q_umsatz, DUPLICATE_RATIO_VOLUME_LOOSE)
        )
    )

    # Je Tag zählt, ob einer der Wege trifft.
    out = (
        xy.assign(gleich=(gleich | stabil).astype(int))
        .groupby(["code_a", "code_b"], as_index=False)["gleich"]
        .sum()
        .rename(columns={"code_a": "a", "code_b": "b"})
    )
    return out[["a", "b", "gleich"]]


def _doppelte_streichen(
    agg: pd.DataFrame,
    tage: list[date],
    series_last: Mapping[str, date] | None,
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Aus jeder Gruppe gleicher Reihen einen Code behalten (#402).

    Gruppen statt Paare: drei Codes auf derselben Reihe sind zwei Paare mit
    einem gemeinsamen Glied, und es darf trotzdem nur einer bleiben.
    Behalten wird der Code, dessen Reihe laut Karte am **längsten
    weiterläuft**. Der jüngere Code trägt die Historie des älteren rückwirkend
    mit (ELV ab 2000, obwohl Anthem erst 2022 umbenannt wurde), die Kurse im
    Fenster sind also dieselben.

    **Warum nicht der damals gehandelte Code.** Die erste Fassung behielt den
    früher endenden (ANTM). Fällt die Umbenennung in die Periode, endet dessen
    Reihe mitten in der Mitgliedschaft, und der Backtest bucht dort ein
    Delisting mit Abschlag (``BacktestConfig.delisting_return``, #401) — für
    eine Firma, die nur ihr Kürzel gewechselt hat. Gemessen an v3: 29 solche
    Fälle. Endet keiner der Codes (echtes Delisting), endet auch der behaltene
    zur selben Zeit, und der Abschlag bleibt, wo er hingehört.
    """
    codes = [str(c) for c in agg["code"]]
    paare = _gleiche_zeilen(tage, codes)
    if paare.empty:
        return agg, []
    tage_je_code = dict(zip(agg["code"].astype(str), agg["n_days"].astype(int), strict=True))

    eltern: dict[str, str] = {}

    def wurzel(c: str) -> str:
        while eltern.get(c, c) != c:
            c = eltern[c]
        return c

    for a, b, gleich in paare.itertuples(index=False):
        kuerzer = min(tage_je_code.get(a, 0), tage_je_code.get(b, 0))
        if gleich < DUPLICATE_MIN_DAYS or kuerzer == 0:
            continue
        if gleich / kuerzer < DUPLICATE_MIN_SHARE:
            continue
        ra, rb = wurzel(str(a)), wurzel(str(b))
        if ra != rb:
            eltern[max(ra, rb)] = min(ra, rb)

    gruppen: dict[str, list[str]] = {}
    for c in eltern:
        gruppen.setdefault(wurzel(c), []).append(c)
    for w in list(gruppen):
        gruppen[w] = sorted({w, *gruppen[w]})

    ende = series_last or {}
    gestrichen: list[tuple[str, str]] = []
    raus: set[str] = set()
    dv = dict(zip(agg["code"].astype(str), agg["dollar_volume"].astype(float), strict=True))
    rang_dv: dict[str, float] = {}
    for glieder in gruppen.values():
        # Spätestes Ende gewinnt; ohne Kartenende zählt ein Code als der
        # kürzeste (kein Beleg, dass er weiterläuft). Bei Gleichstand das
        # Alphabet.
        behalten = min(
            glieder, key=lambda c: (-(ende.get(c) or date.min).toordinal(), c)
        )
        # Die Reihe rankt mit dem höchsten Dollarvolumen ihrer Codes, nicht
        # mit dem des behaltenen: die Codes unterscheiden sich nur im
        # adjustierten Kurs, und sonst hinge die Auswahl am Rand der 500 an
        # der Namenswahl. So behält die Reihe den Platz, den sie in v2 schon
        # hatte, und nur ihr zweiter Platz wird frei.
        rang_dv[behalten] = max(dv[c] for c in glieder)
        for c in glieder:
            if c != behalten:
                gestrichen.append((behalten, c))
                raus.add(c)
    if not raus:
        return agg, []
    agg = agg[~agg["code"].astype(str).isin(raus)].copy()
    neu = agg["code"].astype(str).map(rang_dv)
    agg["dollar_volume"] = neu.fillna(agg["dollar_volume"])
    return agg, sorted(gestrichen)


def _survivorship(
    codes: list[str], as_of: date, alle: list[date] | None = None
) -> Survivorship:
    """Wie viele der Ausgewählten handeln später nicht mehr?

    Gelesen wird eine **Stichprobe der Partitionen nach dem Stichtag** — für
    die Frage „läuft dieses Papier bis zum Lake-Ende weiter?" reicht der Blick
    auf die letzten Querschnitte, und ein Vollscan über tausende Tage kostet
    Minuten für eine Zahl, die nach Sekunden feststeht.

    Bewusst getrennt von der Auswahl: dieselbe Funktion, die hier liest, darf
    im Auswahlpfad nicht vorkommen (siehe Modul-Docstring).
    """
    if alle is None:
        alle = storage.list_day_partitions(US_EQUITY_PREFIX)
    danach = [d for d in alle if d > as_of]
    if not codes or not danach:
        return Survivorship(
            n_selected=len(codes), n_delisted=0, lake_last=max(alle) if alle else None
        )

    lake_last = max(danach)
    # „Handelt noch" heißt: taucht in den letzten Querschnitten auf. Dieselbe
    # Toleranz wie in `resolve` — eine Definition von „aktiv", nicht zwei.
    schwelle = pd.Timestamp(lake_last) - pd.Timedelta(days=DEFAULT_ACTIVE_TOLERANCE_DAYS)
    aktuelle = [d for d in danach if pd.Timestamp(d) >= schwelle]
    if not aktuelle:
        aktuelle = danach[-5:]

    pfade = [
        storage.cache_path(f"{US_EQUITY_PREFIX}/date={t.isoformat()}/*.parquet")
        for t in aktuelle
    ]
    platzhalter = ",".join(["?"] * len(pfade))
    con = storage._duckdb_conn()
    try:
        lebende = {
            str(r[0])
            for r in con.execute(
                f"SELECT DISTINCT code FROM read_parquet([{platzhalter}], union_by_name=true)",
                pfade,
            ).fetchall()
        }
    except Exception as exc:  # pragma: no cover - defekte Partition
        # Kein Beleg ist etwas anderes als „keine Delistings". Ohne Messung
        # bleibt die Zahl 0 und `includes_delisted` False — die vorsichtige
        # Aussage, nicht die schmeichelhafte.
        log.warning("Survivorship-Beleg nicht messbar: %s", exc)
        return Survivorship(n_selected=len(codes), n_delisted=0, lake_last=lake_last)
    finally:
        con.close()

    tot = [c for c in codes if c not in lebende]
    return Survivorship(
        n_selected=len(codes),
        n_delisted=len(tot),
        lake_last=lake_last,
        examples=tuple(sorted(tot)[:8]),
    )


def screen(
    criteria: ScreenCriteria,
    *,
    measure_survivorship: bool = True,
    day_partitions: list[date] | None = None,
) -> ScreenResult:
    """Die Regel zum Stichtag auswerten.

    ``measure_survivorship=False`` lässt den Beleg weg — für die
    Rekonstitution, die ihn einmal über die Vereinigung misst statt einmal je
    Stichtag. Der Default bleibt an: wer einen einzelnen Screen fährt, soll die
    Zahl bekommen, ohne sie anzufordern.

    ``day_partitions`` reicht eine bereits geladene Tagesliste durch (siehe
    ``_fenster``).

    Raises
    ------
    ScreenError
        Wenn im Fenster keine Querschnitte liegen. Ein leeres Universum
        stillschweigend zurückzugeben wäre die teurere Antwort: es sieht aus
        wie „keine Treffer" und ist in Wahrheit „keine Daten".
    """
    tage = _fenster(criteria.as_of, criteria.lookback_days, day_partitions)
    if not tage:
        raise ScreenError(
            f"Keine Querschnitte bis zum {criteria.as_of} im Lake. Der Stichtag "
            "liegt vor dem geladenen Zeitraum — 'python scripts/load_us_equities.py "
            "--status' zeigt, was da ist."
        )

    # Der Lake lädt rückwärts durch die Historie: „irgendwas vor dem Stichtag"
    # ist deshalb keine Zusage, dass es *nahe* am Stichtag liegt. Ohne diese
    # Prüfung würde ein Screen zum 2007-06-29 auf einem Fenster rechnen, das
    # am 2001-09-17 endet — und das Ergebnis trüge trotzdem 2007 als `as_of`
    # in der YAML. Eine falsche Herkunftsangabe ist teurer als ein Abbruch:
    # sie sieht aus wie ein Befund.
    rueckstand = (criteria.as_of - tage[-1]).days
    if rueckstand > MAX_WINDOW_STALENESS_DAYS:
        raise ScreenError(
            f"Der letzte Querschnitt vor dem {criteria.as_of} ist vom {tage[-1]} — "
            f"{rueckstand} Tage davor. Das Fenster läge damit in einem anderen "
            "Zeitraum als der Stichtag, und das Universum trüge trotzdem den "
            "Stichtag als Herkunft. Entweder den Stichtag auf das geladene Ende "
            "legen oder die Historie nachladen ('python scripts/load_us_equities.py "
            "--status' zeigt, wie weit sie reicht)."
        )

    agg = _aggregat(tage)
    kandidaten = int(len(agg))
    trichter: dict[str, int] = {}

    if agg.empty:
        return ScreenResult(
            criteria=criteria,
            window_start=tage[0],
            window_end=tage[-1],
            n_window_days=len(tage),
            rows=agg,
            funnel={"kandidaten": 0},
        )

    trichter["kandidaten"] = kandidaten

    # Reihenfolge ist Semantik: jede Stufe zählt, was *nach* allen vorherigen
    # übrig war. Umsortieren ändert die Zahlen, nicht das Endergebnis.
    noetig = max(1, int(round(criteria.min_coverage * len(tage))))
    vorher = len(agg)
    agg = agg[agg["n_days"] >= noetig]
    trichter[f"zu wenige Handelstage (< {noetig} von {len(tage)})"] = vorher - len(agg)

    vorher = len(agg)
    agg = agg[agg["last_close"] >= criteria.min_price]
    trichter[f"Kurs unter {criteria.min_price:g} $"] = vorher - len(agg)

    abgelehnt: dict[str, str] = {}
    if criteria.true_turnover:
        # Der Katalog filtert hier **vor** der Rechnung: sie liest Zeilen je
        # Papier, und Zehntausende unzulässige kosteten nur Speicher.
        if criteria.allowed_codes is not None:
            vorher = len(agg)
            agg = agg[agg["code"].astype(str).str.upper().isin(criteria.allowed_codes)]
            trichter["nicht im Katalog (Börse/Währung/Art)"] = vorher - len(agg)
        agg, stufen = _rohwerte_anwenden(agg, tage, criteria, abgelehnt)
        trichter.update(stufen)

    vorher = len(agg)
    agg = agg[agg["dollar_volume"] >= criteria.min_dollar_volume]
    trichter[f"Dollarvolumen unter {criteria.min_dollar_volume:,.0f} $"] = vorher - len(agg)

    if criteria.exchanges:
        erlaubt = {e.upper() for e in criteria.exchanges}
        vorher = len(agg)
        agg = agg[agg["exchange"].astype(str).str.upper().isin(erlaubt)]
        trichter[f"Börse nicht in {', '.join(sorted(erlaubt))}"] = vorher - len(agg)

    if criteria.max_volume_share is not None and len(agg) >= MIN_CROSS_SECTION_FOR_SHARE:
        # **Der Anteil wird gegen die Menge gemessen, die die Hürden genommen
        # hat**, nicht gegen alle Kandidaten. Sonst verwässerten zehntausende
        # Papiere ohne nennenswerten Umsatz den Nenner, und die Grenze bedeutete
        # an jedem Stichtag etwas anderes.
        gesamt = float(agg["dollar_volume"].sum())
        if gesamt > 0:
            grenze = gesamt * criteria.max_volume_share
            vorher = len(agg)
            agg = agg[agg["dollar_volume"] <= grenze]
            trichter[
                f"Umsatzanteil über {criteria.max_volume_share:.0%} des Querschnitts"
            ] = vorher - len(agg)

    if criteria.allowed_codes is not None and not criteria.true_turnover:
        # **Vor dem Rang, nicht danach.** Hinterher zu streichen liesse Lücken
        # im Korb: 500 angefordert, 480 geliefert. Die Plätze gehören an die
        # nächstliquiden zulässigen Papiere.
        vorher = len(agg)
        agg = agg[agg["code"].astype(str).str.upper().isin(criteria.allowed_codes)]
        trichter["nicht im Katalog (Börse/Währung/Art)"] = vorher - len(agg)

    # --- v3: zwei Stufen, beide aus und damit wirkungslos in v2 -------------
    # Beide **vor** dem Rang, aus demselben Grund wie der Katalogfilter: die
    # Plätze gehören an die nächstliquiden zulässigen Papiere.
    veraltet: list[str] = []
    if criteria.max_stale_sessions is not None:
        # Sessions sind die Querschnitte im Lake, nicht der Börsenkalender:
        # gegen die Partitionen wird auch das Fenster gebildet.
        grenze_tag = tage[-min(criteria.max_stale_sessions, len(tage))]
        letzter = pd.to_datetime(agg["last_date"]).dt.date
        frisch = letzter >= grenze_tag
        veraltet = sorted(str(c) for c in agg.loc[~frisch, "code"])
        agg = agg[frisch]
        trichter[
            f"kein Kurs in den letzten {criteria.max_stale_sessions} Sessions"
        ] = len(veraltet)

    # --- v4 -----------------------------------------------------------------
    if criteria.exclusions:
        gesperrt = {
            a.code: a.grund for a in criteria.exclusions if a.gilt(criteria.as_of)
        }
        treffer = agg["code"].astype(str).str.upper().map(gesperrt)
        abgelehnt.update(
            {str(c): str(g) for c, g in zip(agg["code"], treffer, strict=True) if pd.notna(g)}
        )
        trichter["von Hand ausgeschlossen (mit Beleg)"] = int(treffer.notna().sum())
        agg = agg[treffer.isna()]

    if criteria.segments is not None:
        fremd = _segment_wechsel(agg, criteria.segments)
        abgelehnt.update(dict.fromkeys(fremd, "Kürzel wechselt im Fenster das Papier"))
        trichter["Kürzel wechselt im Fenster das Papier"] = len(fremd)
        agg = agg[~agg["code"].astype(str).isin(fremd)]

    if criteria.max_liquid_gaps is not None:
        rueckblick = _fenster(criteria.as_of, criteria.gap_lookback_days, day_partitions)
        luecken = rohwerte.liquide_luecken(
            _umsatz_je_tag(rueckblick, [str(c) for c in agg["code"]])
        )
        zuviel = luecken[luecken > criteria.max_liquid_gaps]
        abgelehnt.update({str(c): f"{int(n)} Handelslücken" for c, n in zuviel.items()})
        trichter[
            f"mehr als {criteria.max_liquid_gaps} Lücken in {len(rueckblick)} Sessions"
        ] = len(zuviel)
        agg = agg[~agg["code"].astype(str).isin(set(zuviel.index))]

    doppelt: list[tuple[str, str]] = []
    if criteria.dedupe_series:
        agg, doppelt = _doppelte_streichen(agg, tage, criteria.series_last)
        trichter["doppelte Zeitreihe (Umbenennung)"] = len(doppelt)

    if criteria.true_turnover:
        # Gleichstand nach Code auflösen. Ohne das entscheidet die Reihenfolge
        # der Zeilen: v2 führt am 2014-07-03 auf Rang 500 mal DISCA, mal WBD.
        agg = agg.sort_values(["dollar_volume", "code"], ascending=[False, True])
        agg = agg.reset_index(drop=True)
    else:
        agg = agg.sort_values("dollar_volume", ascending=False).reset_index(drop=True)
    trichter["zulässig"] = len(agg)

    if criteria.rank_from > 1:
        vorher = len(agg)
        agg = agg.iloc[criteria.rank_from - 1 :].reset_index(drop=True)
        trichter[f"Rang unter {criteria.rank_from}"] = vorher - len(agg)

    if criteria.top_n is not None and len(agg) > criteria.top_n:
        letzter = criteria.rank_from + criteria.top_n - 1
        trichter[f"Rang über {letzter}"] = len(agg) - criteria.top_n
        agg = agg.head(criteria.top_n).reset_index(drop=True)

    # Der ausgewiesene Rang ist der **echte** — bei einem verschobenen Band
    # beginnt er nicht bei 1. Sonst sähe ein Korb aus den Rängen 51-550 aus
    # wie einer aus 1-500, und die Regel im YAML widerspräche der Tabelle.
    agg["rank"] = range(criteria.rank_from, criteria.rank_from + len(agg))
    trichter["ausgewählt"] = len(agg)

    codes = [str(c) for c in agg["code"]]
    beleg = (
        _survivorship(codes, criteria.as_of, day_partitions)
        if measure_survivorship
        else Survivorship(n_selected=len(codes), n_delisted=0, lake_last=None)
    )
    return ScreenResult(
        criteria=criteria,
        window_start=tage[0],
        window_end=tage[-1],
        n_window_days=len(tage),
        rows=agg,
        funnel=trichter,
        survivorship=beleg,
        duplicates=tuple(doppelt),
        stale=tuple(veraltet),
        rejected=abgelehnt,
    )

# ---------------------------------------------------------------------------
# Periodische Rekonstitution (#255) — die Regel über die Zeit statt zum Tag


#: Erlaubte Rekonstitutions-Frequenzen als Text: ``"6M"``, ``"12M"``, ``"1Y"``.
#: Untergrenze ist ein Monat — häufiger zu screenen misst nicht mehr Wahrheit,
#: sondern mehr Rauschen: der Liquiditätsmedian über 60 Handelstage ändert sich
#: nicht wöchentlich, die Handelskosten des Umschlags schon.
_REBALANCE_RE = re.compile(r"^\s*(\d{1,2})\s*([MY])\s*$", re.IGNORECASE)

#: Obergrenze. Wer seltener als alle zwei Jahre neu schirmt, hat einen
#: Schnappschuss mit Zwischenstopps, keine Mitgliedschaft.
MAX_REBALANCE_MONTHS = 24

#: Obergrenze für die **Zahl** der Stichtage. Der Takt allein begrenzt sie
#: nicht: `1M` über 26 Jahre sind 310 Stichtage, also 310 Fenster-Aggregate à
#: 60 Partitionen — rund 18.600 Partitionslesungen in einem HTTP-Request, den
#: kein Router-Timeout überlebt. 60 trägt 30 Jahre halbjährlich, 15 Jahre
#: quartalsweise oder 5 Jahre monatlich; darüber ist die Absage die ehrlichere
#: Antwort als ein Lauf, der nach zehn Minuten abbricht.
MAX_STICHTAGE = 60


def parse_rebalance(value: str) -> int:
    """``"6M"`` → 6, ``"1Y"`` → 12. Gibt Monate zurück.

    Eigene Funktion statt eines Enums, weil der Wert im YAML steht und dort
    lesbar bleiben soll. Ein ``rebalance: 6M`` erklärt sich; ein
    ``rebalance: SEMI_ANNUAL`` erklärt sich auch, aber nur, wenn man weiß,
    dass es die Konstante gibt.
    """
    m = _REBALANCE_RE.match(str(value or ""))
    if not m:
        raise ScreenError(
            f"'{value}' ist keine Rekonstitutions-Frequenz. Erwartet wird "
            "'<n>M' oder '<n>Y' — z.B. 6M für halbjährlich."
        )
    monate = int(m.group(1)) * (12 if m.group(2).upper() == "Y" else 1)
    if monate < 1 or monate > MAX_REBALANCE_MONTHS:
        raise ScreenError(
            f"Rekonstitution alle {monate} Monate liegt außerhalb von 1.."
            f"{MAX_REBALANCE_MONTHS}. Häufiger misst Rauschen statt Liquidität, "
            "seltener ist ein Schnappschuss mit Zwischenstopps."
        )
    return monate


def _plus_monate(d: date, monate: int) -> date:
    """Monatsarithmetik ohne dateutil — Monatsenden werden gekürzt.

    Der 31.08. plus einen Monat ist der 30.09., nicht der 01.10.

    **Immer vom Anker rechnen, nie vom Vorgänger.** Gesteppt ist die Kürzung
    keine einmalige Klammer, sondern eine Ratsche: 31.01. → 28.02. → *28.03.*
    → 28.04., und ab dem dritten Stichtag liegt die ganze Reihe dauerhaft auf
    dem 28. Der Kalender, den man liest, wäre dann ein anderer als der, den
    `rebalance: 1M` verspricht — und aus `(as_of, rebalance)` nicht mehr
    reproduzierbar. Vom Anker: 31.01. → 28.02. → 31.03. → 30.04.
    """
    m = d.month - 1 + monate
    jahr, monat = d.year + m // 12, m % 12 + 1
    return date(jahr, monat, min(d.day, monthrange(jahr, monat)[1]))


@dataclass(frozen=True)
class ReconstitutionPeriod:
    """Eine Mitgliedschaftsperiode samt ihrer Herkunft.

    ``as_of`` ist der Stichtag, an dem geschirmt wurde; ``start`` ist der Tag,
    ab dem die Auswahl gilt. Beide sind derselbe Tag — dieselbe Konvention wie
    beim Schnappschuss, dessen ``usable_window.start`` ebenfalls der Stichtag
    ist. Die Auswahl kannte nur Daten **bis** zu diesem Tag; der Signal-Lag der
    Strategie liegt darüber, nicht darunter.
    """

    as_of: date
    start: date
    end: date | None
    symbols: tuple[str, ...]
    n_added: int
    n_removed: int
    n_candidates: int
    liquidity_floor: float
    window_start: date
    window_end: date
    #: Der erste Stichtag hat keinen Vorgänger — gesetzt vom Erzeuger, damit
    #: `turnover` das nicht aus `n_added == 0` raten muss (was auch ein
    #: Stichtag ohne jede Veränderung wäre, und das ist etwas anderes).
    is_first: bool = False
    #: Der Trichter dieses Stichtags. Mitgeführt statt später nachgerechnet:
    #: „warum sind da nur drei Namen drin" ist auch bei einer Rekonstitution
    #: die erste Rückfrage, und ein zweiter Screen-Lauf für die Antwort wäre
    #: derselbe Lauf ein zweites Mal.
    funnel: dict[str, int] = field(default_factory=dict)
    #: Wie ``ScreenResult.duplicates`` / ``.stale`` — leer in v2.
    duplicates: tuple[tuple[str, str], ...] = ()
    stale: tuple[str, ...] = ()
    #: Wie ``ScreenResult.rejected`` — leer bis v3.
    rejected: dict[str, str] = field(default_factory=dict)

    @property
    def n_symbols(self) -> int:
        return len(self.symbols)

    @property
    def turnover(self) -> float | None:
        """Anteil neuer Namen an diesem Stichtag — ``None`` für den ersten.

        Beim ersten Stichtag ist *alles* neu, und genau deshalb steht dort
        keine Zahl: eine 100 % im Median würde jede Aussage über den Umschlag
        verfälschen, ohne etwas über ihn zu sagen.
        """
        if self.is_first:
            return None
        return self.n_added / self.n_symbols if self.n_symbols else 0.0


@dataclass(frozen=True)
class Reconstitution:
    """Was die Regel über mehrere Stichtage ergab — samt Umschlag.

    Der Rückgabewert von ``reconstitute``. Er trägt die Mitgliedschaft
    (``periods``) und die Zahl, die über die Vertretbarkeit des Schnappschusses
    entscheidet (``drift``).
    """

    criteria: ScreenCriteria
    rebalance_months: int
    until: date
    periods: tuple[ReconstitutionPeriod, ...]
    survivorship: Survivorship

    @property
    def n_periods(self) -> int:
        return len(self.periods)

    @property
    def union(self) -> list[str]:
        alle: set[str] = set()
        for p in self.periods:
            alle |= set(p.symbols)
        return sorted(alle)

    @property
    def turnovers(self) -> list[float]:
        return [p.turnover for p in self.periods if p.turnover is not None]

    @property
    def median_turnover(self) -> float:
        werte = sorted(self.turnovers)
        if not werte:
            return 0.0
        mitte = len(werte) // 2
        if len(werte) % 2:
            return werte[mitte]
        return (werte[mitte - 1] + werte[mitte]) / 2

    @property
    def max_turnover(self) -> float:
        return max(self.turnovers, default=0.0)

    @property
    def liquidity_floor(self) -> float:
        """Der **niedrigste** Boden über alle Perioden.

        Die Kostenklasse gilt für das ganze Universum über den ganzen Zeitraum,
        also bestimmt sie der schwächste Titel am schwächsten Stichtag. Den
        Mittelwert zu nehmen wäre der Fehler in die billige Richtung.
        """
        return min((p.liquidity_floor for p in self.periods), default=0.0)

    @property
    def drift(self) -> float:
        """Anteil des **ersten** Korbs, der am letzten Stichtag fehlt.

        Die Zahl, die die eigentliche Frage beantwortet: wäre ein Schnappschuss
        vertretbar gewesen? Bei 0,39 hätte ein Backtest auf der Liste vom
        ersten Stichtag am Ende zu 39 % aus Namen bestanden, die die Regel dort
        längst nicht mehr wählt — und die er trotzdem weitergehandelt hätte.
        """
        if self.n_periods < 2:
            return 0.0
        erste, letzte = set(self.periods[0].symbols), set(self.periods[-1].symbols)
        if not erste:
            return 0.0
        return 1.0 - len(erste & letzte) / len(erste)

    def churn_note(self) -> str:
        if self.n_periods < 2:
            return "Nur ein Stichtag — das ist ein Schnappschuss, kein Umschlag."
        return (
            f"{self.n_periods} Stichtage alle {self.rebalance_months} Monate. "
            f"Median-Umschlag {self.median_turnover:.1%} je Rekonstitution "
            f"(max. {self.max_turnover:.1%}). Vom Korb des "
            f"{self.periods[0].as_of} fehlen am {self.periods[-1].as_of} "
            f"{self.drift:.1%} — so falsch wäre ein Schnappschuss geworden."
        )


def reconstitute(
    criteria: ScreenCriteria,
    *,
    rebalance: str = "6M",
    until: date | None = None,
) -> Reconstitution:
    """Die Regel alle N Monate neu auswerten — zeitvariable Mitgliedschaft.

    Der Unterschied zu ``screen`` ist nicht die Menge der Läufe, sondern die
    Aussage. Ein Screen sagt: *das war das Universum am 30.06.2007*. Eine
    Rekonstitution sagt: *das war es an jedem Stichtag bis heute* — und macht
    damit sichtbar, was der Schnappschuss verschweigt, nämlich alles, was nach
    seinem Stichtag an die Börse kam.

    Jede Periode hält die Point-in-time-Garantie einzeln: ``screen`` liest zu
    keinem Stichtag über diesen hinaus. Die Reihenfolge der Stichtage ändert
    daran nichts, weil keiner vom anderen weiß.

    Parameters
    ----------
    criteria
        Die **Vorlage**. ``as_of`` ist der erste Stichtag; alle weiteren sind
        derselbe Filtersatz zu einem späteren Tag.
    rebalance
        ``"6M"``, ``"1Y"``, … siehe ``parse_rebalance``.
    until
        Letzter möglicher Stichtag. Ohne Angabe das Ende des **längsten
        zusammenhängenden** Blocks im Lake — nicht die letzte Partition
        überhaupt: das ist ein Extremum und kann eine Streu-Partition aus
        einem alten Testlauf sein.

    Raises
    ------
    ScreenError
        Wenn ein einzelner Stichtag nicht auswertbar ist. **Bewusst ein
        Abbruch, kein Überspringen:** einen fehlenden Stichtag stillschweigend
        auszulassen hieße, den vorherigen Korb weiterlaufen zu lassen — genau
        der Schnappschuss-Fehler, nur lokal und unsichtbar. Auch wenn weniger
        als zwei Stichtage herauskommen: das ist ein Schnappschuss, und dafür
        gibt es ``screen``.
    """
    monate = parse_rebalance(rebalance)
    alle_tage = storage.list_day_partitions(US_EQUITY_PREFIX)
    if not alle_tage:
        raise ScreenError(
            "Keine Querschnitte im Lake — eine Rekonstitution braucht Historie, "
            "nicht nur einen Stichtag."
        )
    # NICHT `alle_tage[-1]`: das ist ein Extremum, nicht die Front. Am
    # 2026-08-15 lag im Lake eine Streu-Partition vom Sommer 2011 aus einem
    # frühen Loader-Test; der Default hätte damit Stichtage bis 2011 erzeugt
    # und wäre im ersten Loch abgebrochen — mit einer Meldung, die den
    # Stichtag beschuldigt statt die Partition.
    block = storage.longest_run(alle_tage)
    ende = until or (block[1] if block else alle_tage[-1])

    # **Auch der Beleg rechnet nur im Block.** Sonst ankert `_survivorship`
    # sein `lake_last` auf der Streu-Partition von 2011 und hält jedes Papier
    # für tot, das dort nicht handelt — gemessen: 4 von 4 statt 1 von 4, mit
    # allen noch handelnden Namen als Beispiele. Diese Zahl landet als
    # `delisted_after_as_of` in der YAML, unter einem Kommentar, der sie
    # „GEMESSEN, nicht behauptet" nennt. Eine erfundene Messung ist teurer als
    # gar keine.
    im_block = [d for d in alle_tage if d <= ende] if block else alle_tage
    if ende < criteria.as_of:
        raise ScreenError(
            f"Das Ende {ende} liegt vor dem ersten Stichtag {criteria.as_of}."
        )

    stichtage: list[date] = []
    i = 0
    while True:
        t = _plus_monate(criteria.as_of, i * monate)
        if t > ende:
            break
        stichtage.append(t)
        i += 1
        if i > MAX_STICHTAGE:
            raise ScreenError(
                f"Mehr als {MAX_STICHTAGE} Stichtage zwischen {criteria.as_of} "
                f"und {ende} im {monate}-Monats-Raster. Jeder Stichtag ist ein "
                "eigener Screen über 60 Tagesquerschnitte — das ist kein Lauf "
                "mehr, sondern ein Batch-Job. Gröberen Takt wählen oder den "
                "Zeitraum kürzen."
            )
    if len(stichtage) < 2:
        raise ScreenError(
            f"Zwischen {criteria.as_of} und {ende} liegt nur ein Stichtag im "
            f"{monate}-Monats-Raster. Das ist ein Schnappschuss — dafür ist "
            "`screen` da, und der sagt auch dazu, dass er einer ist."
        )

    perioden: list[ReconstitutionPeriod] = []
    vorher: set[str] = set()
    for i, tag in enumerate(stichtage):
        teil = replace(criteria, as_of=tag)
        try:
            res = screen(teil, measure_survivorship=False, day_partitions=im_block)
        except ScreenError as exc:
            raise ScreenError(
                f"Stichtag {tag} ({i + 1} von {len(stichtage)}) ist nicht "
                f"auswertbar: {exc} — Rekonstitution abgebrochen. Einen "
                "Stichtag zu überspringen hieße, den Korb davor "
                "weiterzuschreiben, und das ist die Verzerrung, gegen die "
                "diese Funktion gebaut ist."
            ) from exc
        if not res.symbols:
            raise ScreenError(
                f"Stichtag {tag} wählt kein Papier aus. Der Trichter: "
                f"{res.funnel}. Eine leere Periode wäre ein Zeitraum ohne "
                "Universum."
            )
        jetzt = set(res.symbols)
        perioden.append(
            ReconstitutionPeriod(
                as_of=tag,
                start=tag,
                end=stichtage[i + 1] if i + 1 < len(stichtage) else None,
                symbols=tuple(res.symbols),
                n_added=len(jetzt - vorher) if i else 0,
                n_removed=len(vorher - jetzt) if i else 0,
                n_candidates=int(res.funnel.get("kandidaten", 0)),
                liquidity_floor=res.liquidity_floor,
                window_start=res.window_start,
                window_end=res.window_end,
                is_first=i == 0,
                funnel=dict(res.funnel),
                duplicates=res.duplicates,
                stale=res.stale,
                rejected=res.rejected,
            )
        )
        vorher = jetzt

    vereinigung = sorted({s for p in perioden for s in p.symbols})
    return Reconstitution(
        criteria=criteria,
        rebalance_months=monate,
        until=ende,
        periods=tuple(perioden),
        # Einmal über die Vereinigung, zum letzten Stichtag: „wie viele der je
        # Ausgewählten handeln am Ende nicht mehr?" Je Periode gemessen wäre
        # dieselbe Frage n-mal gestellt und n-mal teuer beantwortet.
        survivorship=_survivorship(vereinigung, stichtage[-1], im_block),
    )


def membership_from(reconstitution: Reconstitution) -> Membership:
    """Die Mitgliedschaft, die aus einer Rekonstitution folgt.

    Getrennt gehalten, weil die beiden Seiten verschiedene Leben haben: die
    Rekonstitution ist ein einmaliger Messvorgang mit Trichter und Umschlag,
    die Mitgliedschaft ist das, was danach in der YAML steht und jeden Backtest
    begrenzt.
    """
    from quantrace.membership import Membership, MembershipPeriod

    return Membership(
        periods=tuple(
            MembershipPeriod(start=p.start, end=p.end, symbols=frozenset(p.symbols))
            for p in reconstitution.periods
        ),
        frequency=f"{reconstitution.rebalance_months}M",
    )


__all__ = [
    "DEFAULT_LOOKBACK_DAYS",
    "MIN_SUPPORTED_DOLLAR_VOLUME",
    "ScreenCriteria",
    "ScreenError",
    "ScreenResult",
    "Survivorship",
    "MAX_REBALANCE_MONTHS",
    "MAX_STICHTAGE",
    "Reconstitution",
    "ReconstitutionPeriod",
    "membership_from",
    "parse_rebalance",
    "reconstitute",
    "mit_otc_von_heute",
    "screen",
    "segmente_laden",
    "splits_laden",
    "zusatzregeln",
]
