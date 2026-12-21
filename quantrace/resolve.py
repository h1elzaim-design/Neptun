"""Schicht 2 — aus Tagesquerschnitten werden Zeitreihen mit Identität.

Schicht 1 (``us_equities/date=…``) hält fest, was EODHD an einem Tag geliefert
hat: ein Querschnitt mit ``code``, sonst nichts. Für einen Backtest braucht man
die andere Achse — **eine Reihe pro Wertpapier über die Zeit**. Der Schritt
dazwischen ist keine Umsortierung, sondern eine Behauptung: *diese Zeile vom
2003 und jene von 2024 gehören demselben Papier.*

Genau diese Behauptung geht schief, wenn man sie dem Ticker überlässt::

    tot     BBBY_old   Bed Bath & Beyond Inc     ISIN US0758961009
    tot     BBBYQ      Bed Bath & Beyond Inc.    ISIN US0758961009
    aktiv   BBBY       Bed Bath & Beyond, Inc.   ISIN US6903701018   ← Overstock

Overstock kaufte die Marke aus der Insolvenzmasse. Wer `code == "BBBY"` über
die ganze Historie verkettet, ersetzt einen Totalverlust durch den Kursverlauf
einer fremden Firma — und zwar lückenlos, ohne Fehlermeldung.

## Die drei Regeln, die dieses Modul durchsetzt

**1 · Ein Code wird an langen Lücken zerschnitten.** Verschwindet ein Code für
länger als ``gap_days`` und taucht wieder auf, sind das zwei Segmente und damit
zwei Instrumente. Die Schwelle ist bewusst grob: ein fälschlich *getrenntes*
Papier ist eine fragmentierte Reihe, die man sieht — ein fälschlich
*verschmolzenes* ist eine falsche Historie, die man nicht sieht. Nur einer der
beiden Fehler ist teuer, also fällt die Voreinstellung auf die sichere Seite.

**2 · Ein Code wird auch ohne Lücke zerschnitten, wenn das Kursniveau
bricht.** Regel 1 fängt nur, was verschwindet und wiederkommt — und genau das
tun die interessanten Fälle nicht::

    PGD      2012-06-18      25,50 →  17.640,30    kein Tag Pause
    MABANEE  2009-11-16       0,69 →     710,00    kein Tag Pause
    KFH-CL   2009-11-16       1,14 →   1.140,00    kein Tag Pause

Für Regel 1 ist das **ein** Papier, und ein Backtest liest eine Reihe, in der
zwei Firmen stecken: derselbe Fehler wie BBBY, nur ohne die Lücke, an der man
ihn sähe. Am 2026-09-08 über ``us_top500_liquid`` gezählt — 63 Papiere tragen
zwei Instrumente hintereinander unter *einem* Segmentschlüssel.

**Was echte Splits davor schützt, ist nicht die Schwelle, sondern der
Aktionsfaktor.** ``adjusted_close`` ist zum Abrufzeitpunkt split-adjustiert:
bei einem Split springt ``close``, ``adjusted_close`` läuft stetig weiter, und
das Verhältnis der beiden springt zwangsläufig gegenläufig mit. Bei einem
Instrumentwechsel steht es still, weil beide Spalten denselben neuen Kurs
tragen. Das folgt aus der Definition der Spalten, nicht aus einer Stichprobe —
nachgemessen ist es trotzdem (siehe ``DEFAULT_FAKTOR_TOLERANZ``).

**3 · Eine heute erhobene ISIN gilt nur für ein heute noch lebendes Segment.**
Die Karte in ``data/instruments.yaml`` ordnet ``BBBY`` der ISIN von *Overstock*
zu — das ist korrekt für heute und grundfalsch für 2019. Deshalb bekommt ein
Segment die ISIN nur, wenn es bis ans Ende des geladenen Fensters reicht. Jedes
frühere Segment ist historisch und bekommt einen synthetischen Schlüssel, der
sich nicht als ISIN ausgibt.

Was dabei **nicht** passiert: aus einem fehlenden ISIN-Eintrag wird nie
stillschweigend „dann eben der Ticker". Ein synthetischer Schlüssel ist als
solcher markiert (``identity_source``), damit ein Lauf darauf eine bewusste
Entscheidung bleibt und keine Verwechslung.

## Schlüsselformat

``isin.US0378331005``    — belegt, prüfsummengeprüft, Segment noch aktiv
``code.AAPL.US.s1``     — synthetisch: Code, Börse, laufendes Segment

Beide sind pfadsicher (nur ``[A-Za-z0-9._-]``) und tragen ihre Herkunft im
Namen. Wer in einem Backtest-Ergebnis ``code.…`` liest, weiß ohne Nachschlagen,
dass die Identität dieser Reihe eine Konstruktion ist.

Der Bau läuft **ohne EODHD-Netz** — nur Lake-Read und Lake-Write. Das ist der
Grund, warum Schicht 1 roh bleibt: eine korrigierte Zuordnungsregel kostet
einen Rebuild, keinen zweiten Download.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from quantrace import storage
from quantrace.instruments import (
    US_EQUITY_PREFIX,
    isin_checksum_ok,
    load_instrument_map,
    normalise_isin,
)

log = logging.getLogger(__name__)

#: Wohin Schicht 2 schreibt. Bewusst ein eigener Prefix und nicht ``raw/``:
#: das Hive-Schema ist ein anderes, und ein gemischtes Verzeichnis wäre für
#: DuckDB ein Schema-Konflikt beim ersten Glob.
RESOLVED_PREFIX = "us_equities_resolved"

#: Die Instrumenten-Übersicht der Schicht. Eine Datei, damit Coverage und
#: Auswahl **einen** Read kosten und nicht einen pro Instrument.
MANIFEST_PATH = f"{RESOLVED_PREFIX}/_manifest.parquet"
#: Die Handelstage des Lakes — Tage, an denen **mindestens ein** Code eine
#: Kurszeile hat. Nicht dasselbe wie die Partitionsliste: ein leeres Parquet
#: ist eine Partition ohne Handelstag, und der Loader schreibt solche bewusst.
#: Gebraucht wird das für die Lückenmessung, die in *Lake*-Handelstagen zählt
#: und nicht in Kalendertagen (#313).
LAKE_DAYS_PATH = f"{RESOLVED_PREFIX}/_lake_days.parquet"

#: Ab wann eine Lücke als Besitzerwechsel gilt — in **Lake-Handelstagen**,
#: nicht in Kalendertagen.
#:
#: Ein Jahr ist grob und soll es sein. Handelsaussetzungen über mehr als ein
#: Jahr enden fast immer im Delisting; Ticker werden nach einer Pleite typisch
#: binnen Monaten neu vergeben. Wer die Schwelle senkt, zerlegt mehr echte
#: Reihen (sichtbarer Schaden); wer sie hebt, verkettet mehr fremde
#: (unsichtbarer Schaden).
#:
#: **Warum Handelstage und nicht Kalendertage — der Fehler vom 2026-08-12.**
#: Der Lake lädt die Historie in Blöcken, und dazwischen liegen Löcher. Am
#: 2026-08-12 sah er so aus::
#:
#:     1996-01-02 … 1999-09-29     ← Block aus dem ersten Ladelauf
#:     2000-01-03 … 2001-09-17     ← Block aus dem laufenden
#:     2011-07-01 … 2011-08-25     ← Streu-Partitionen aus einem Loader-Test
#:
#: Zwischen 2001 und 2011 liegen 3.574 Kalendertage — und **keine einzige
#: Partition**. In Kalendertagen gemessen sah damit *jeder* Code, der in beiden
#: Blöcken vorkommt, wie ein Besitzerwechsel aus: 16.396 von 58.607 Segmenten
#: wurden als „abgelöst" markiert, also 28 %. Real sind das Datenlücken, keine
#: Übernahmen.
#:
#: Die Folgen wären still gewesen: fragmentierte Instrument-Schlüssel, und
#: `resolve_cik` hätte für 16.396 Codes `recycled` gemeldet — also keine
#: Fundamentaldaten, mit einer Begründung, die nicht stimmt.
#:
#: In Lake-Handelstagen gemessen verschwindet das Problem: wo keine Partition
#: liegt, hat auch niemand gehandelt, und die Abwesenheit eines Codes sagt
#: nichts über ihn aus. Die Lücke zählt nur, wenn der Code fehlte, **während
#: andere handelten**.
DEFAULT_GAP_TRADING_DAYS = 252

#: Wie nah ein Segment ans Ende des geladenen Fensters reichen muss, um als
#: „lebt heute noch" zu gelten — und damit eine ISIN aus der Karte zu bekommen.
#: Grosszügig, weil der Lake beim Laden hinterherhinkt und ein Papier nicht
#: deshalb historisch wird, weil der Bulk-Load drei Wochen alt ist.
DEFAULT_ACTIVE_TOLERANCE_DAYS = 45

#: Wie viele Bars ein **beendetes** späteres Segment mindestens tragen muss,
#: damit es das frühere ablöst. Segmente, die bis an die Front reichen, sind
#: ausgenommen — dort ist die Frage nicht entscheidbar (siehe unten).
#:
#: **Der Fall.** Am 2026-08-27 im Lake gemessen: von 4.457 Ablösungen hingen
#: **304 an einem späteren Segment mit genau einem Bar**. `ICTXX` und `CAGXX`
#: etwa je einer am 2012-08-01 — derselbe Tag, nach 3.837 bzw. 3.836 Bars
#: Historie, danach nie wieder. Zwei Codes, ein Tag, je eine Zeile: ein
#: Zombie-Ticker in einem einzelnen Querschnitt, keine Firma.
#:
#: Die Folge war nicht nur eine schiefe Zahl. `resolve_symbols` bricht ab,
#: sobald zwei Segmente das Fenster schneiden — zu Recht, das ist der
#: BBBY-Schutz. Dieser eine Bar machte damit jeden Backtest über den Code
#: unmöglich, mit der Begründung, er habe den Besitzer gewechselt. Er hatte
#: nicht.
#:
#: **Warum aktive Segmente ausgenommen bleiben.** Ein kurzes Segment *an der
#: Front* ist von einer echten Neunotierung nicht zu unterscheiden: `KENT` trug
#: am 2026-08-27 genau 34 Bars seit dem 2014-12-16, und BBBYs Nachfolger hatte
#: am Anfang auch nicht mehr. Wer dort stillschweigend die alte Reihe
#: zurückgibt, begeht genau den BBBY-Fehler, nur später. Beendet **und** kurz
#: ist dagegen eine abgeschlossene Aussage: eine Firma, die einen Tag existiert
#: hat, hat es nicht gegeben. Und weil die Front nächtlich wandert, entscheidet
#: sich der offene Fall von selbst — eine echte Neunotierung wächst über die
#: Schwelle, ein Zombie bleibt stehen, wo er steht.
#:
#: **Die Zahl ist ein Urteil, keine Messung.** Die Verteilung der Ablösungen
#: hat keinen Knick (6,8 % unter 2 Bars, 17,3 % unter 5, 35,0 % unter 20,
#: 49,4 % unter 60): die Daten sagen, was jede Wahl kostet, nicht welche
#: richtig ist. Ein Handelsmonat ist der Kompromiss.
#:
#: Die Fehlerrichtung stimmt: wird ein Segment übergangen, **fehlen seine Tage**
#: im Ergebnis. In die fremde Reihe geraten können sie nicht, weil
#: `materialise` je Instrument auf `date BETWEEN first AND last` joint.
#: Weglassen statt erfinden — dieselbe Richtung wie überall sonst hier.
DEFAULT_MIN_SEGMENT_BARS = 20

#: Um wieviele Zehnerpotenzen der Kurs von einem Handelstag zum nächsten
#: springen muss, damit das als **Wechsel des Instruments** gilt und nicht als
#: Kursbewegung.
#:
#: **Warum es diese zweite Regel braucht.** Die Lückenregel oben fängt nur den
#: Fall, in dem ein Code verschwindet und wiederkommt. ``PGD`` verschwindet
#: nicht: am 2012-06-18 läuft der Ticker von 25,50 auf 17.640,30 weiter, ohne
#: einen Tag Pause. ``MABANEE`` ebenso (0,69 → 710,00 am 2009-11-16),
#: ``KFH-CL``, ``PVD``, ``HUMANSOFT``, ``MGROS``. Für die Lückenregel ist das
#: **ein** Papier, und der Backtest liest eine Reihe, in der zwei Firmen
#: stecken — derselbe Fehler wie BBBY, nur ohne Lücke.
#:
#: Zwei Dekaden sind Faktor 100 und liegen weit jenseits eines Handelstages.
#: Die gemessenen Fälle liegen bei 2,5 bis 3,3.
DEFAULT_NIVEAU_DEKADEN = 2.0

#: Wann der Aktionsfaktor ``adjusted_close / close`` als **unbewegt** gilt.
#:
#: **Das ist die Regel, die echte Splits verschont**, und sie folgt aus der
#: Definition der Spalten, nicht aus einer Stichprobe: ``adjusted_close`` ist
#: zum Abrufzeitpunkt split-adjustiert. Bei einem echten Split springt ``close``
#: und ``adjusted_close`` läuft stetig weiter — das Verhältnis springt
#: **zwangsläufig gegenläufig**, exakt um den Split-Faktor. Bei einem
#: Instrumentwechsel tragen beide Spalten denselben neuen Kurs, und das
#: Verhältnis steht.
#:
#: Am 2026-09-08 über 34 Kurssprünge nachgemessen. Bei den Splits bewegt sich
#: der Faktor exakt gegenläufig::
#:
#:     AAPL 2020-08-31   close -0,588 Dekaden   Faktor +0,602
#:     NVDA 2024-06-10   close -0,997 Dekaden   Faktor +1,000
#:     CMG  2024-06-26   close -1,698 Dekaden   Faktor +1,699
#:
#: Bei den Instrumentwechseln steht er auf null::
#:
#:     MABANEE 2009-11-16   close +3,012 Dekaden   Faktor 0,0000
#:     PGD     2012-06-18   close +2,840 Dekaden   Faktor 0,0000
#:     PVD     2012-06-18   close +2,460 Dekaden   Faktor 0,0000
#:
#: Ohne diese zweite Bedingung zerschnitte die Regel jeden Reverse-Split über
#: 1:100 — und ein fälschlich getrenntes Papier ist zwar der billigere Fehler
#: (siehe ``DEFAULT_GAP_TRADING_DAYS``), aber kein guter.
DEFAULT_FAKTOR_TOLERANZ = 0.02

#: Wieviele Bars nach einem Kurssprung das neue Niveau halten muss, damit er
#: als **Instrumentwechsel** zählt und nicht als kaputte Zeile.
#:
#: **Warum es diese zweite Bedingung braucht.** Ohne sie zerlegte die Regel am
#: 2026-09-08 ``DIC`` in 160 Segmente: dort wechselt der Kurs *täglich*
#: zwischen 0,67 und 30.000, und jeder Wechsel sah aus wie ein Bruch. Über den
#: ganzen Lake waren es 178 Codes mit mehr als zwanzig Segmenten, ``AAK`` mit
#: 1.218 — jedes davon eine eigene Partition für ein paar Bars.
#:
#: Ein Instrumentwechsel passiert **einmal**. Springt der Kurs zurück, war es
#: eine kaputte Zeile, und die gehört ins Korrektur-Register, nicht in die
#: Identität. Das ist dieselbe Unterscheidung, die #324 „Ausschlag gegen
#: Stufe" nennt — sie fehlte hier zunächst.
#:
#: Zwanzig, weil ``DEFAULT_MIN_SEGMENT_BARS`` dieselbe Zahl benutzt: ein
#: Segment, das kürzer ist, löst ohnehin nichts ab.
MIN_NIVEAU_BARS = 20

_SAFE_KEY_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class Segment:
    """Ein zusammenhängender Lebensabschnitt eines Codes."""

    code: str
    exchange: str
    index: int
    first: date
    last: date
    n_bars: int

    @property
    def synthetic_key(self) -> str:
        code = _SAFE_KEY_RE.sub("-", self.code.strip().upper()) or "UNKNOWN"
        exch = _SAFE_KEY_RE.sub("-", (self.exchange or "US").strip().upper()) or "US"
        return f"code.{code}.{exch}.s{self.index}"


@dataclass
class IdentityMap:
    """Das Ergebnis der Auflösung: Segmente mit Schlüsseln, plus Kennzahlen.

    ``rows`` ist die eigentliche Karte (ein Eintrag je Segment). Die Zähler
    daneben sind kein Beiwerk — sie beantworten die Frage „mit welcher
    Genauigkeit", ohne dass jemand die Karte selbst auszählen muss.
    """

    rows: list[dict] = field(default_factory=list)
    lake_first: date | None = None
    lake_last: date | None = None
    gap_trading_days: int = DEFAULT_GAP_TRADING_DAYS
    min_segment_bars: int = DEFAULT_MIN_SEGMENT_BARS

    @property
    def n_instruments(self) -> int:
        return len(self.rows)

    @property
    def n_with_isin(self) -> int:
        return sum(1 for r in self.rows if r["identity_source"] == "isin")

    @property
    def n_superseded(self) -> int:
        """Segmente, die *vor* einem späteren Segment desselben Codes liegen.

        Das ist die Zahl, die den BBBY-Fall zählt: jedes dieser Segmente wäre
        bei naiver Verkettung stillschweigend in einer fremden Reihe gelandet.
        """
        return sum(1 for r in self.rows if r["superseded"])

    @property
    def n_short(self) -> int:
        """Segmente unter der Schwelle — die Fälle, die nichts ablösen können.

        Sie stehen neben ``n_superseded``, weil erst beide zusammen die Frage
        beantworten, ob eine Ablösung ein Besitzerwechsel war: ein Feed, der
        Zombie-Ticker in einzelne Querschnitte streut, produziert beliebig
        viele Segmente, die wie ein Neuanfang aussehen.
        """
        return sum(1 for r in self.rows if r["n_bars"] < self.min_segment_bars)

    def to_frame(self) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame(columns=list(_MANIFEST_COLUMNS))
        df = pd.DataFrame(self.rows)
        return df[list(_MANIFEST_COLUMNS)].sort_values("instrument").reset_index(drop=True)


_MANIFEST_COLUMNS = (
    "instrument",
    "code",
    "exchange",
    "segment",
    "identity_source",
    "isin",
    "first",
    "last",
    "n_bars",
    "superseded",
    "active",
)


def _prices_glob() -> str:
    return storage.cache_path(f"{US_EQUITY_PREFIX}/date=*/*.parquet")


#: Ab wann Schicht 1 überhaupt gelesen wird. Alles davor bleibt im Lake
#: liegen — es wird nur nie gelesen.
#:
#: **Der Grund ist nicht Sparsamkeit, sondern eine Lücke.** Der Lake besteht
#: aus zwei Blöcken: ``1996-01-02 … 1999-09-29`` und ``2000-01-03 …`` heute,
#: dazwischen fehlen 65 NYSE-Sessions. Sie werden bewusst nicht nachgeladen
#: (`docs/PLAN.md` §1: es würde Segmentgrenzen und damit Instrument-Schlüssel
#: bewegen, für Jahre, die niemand liest). Damit trägt **jede** Zeitreihe, die
#: beide Blöcke umfasst, ein stilles Loch von drei Monaten — eine Reihe, die
#: lückenlos aussieht und es nicht ist. Genau die Sorte Fehler, die keine
#: Fehlermeldung wirft.
#:
#: Dass der Schnitt nebenbei 946 der 6.791 Tagespartitionen (13,9 %) von jedem
#: Vollscan nimmt, ist die Zugabe, nicht der Zweck.
#:
#: Überschreibbar mit ``QUANTRACE_LAKE_START`` (ISO-Datum). ``none`` hebt die
#: Grenze auf — dann gilt wieder der ganze Lake **samt** seiner Lücke.
DEFAULT_LAKE_START = date(2000, 1, 1)


def lake_start() -> date | None:
    """Die Untergrenze für jeden Lesezugriff auf Schicht 1.

    ``None`` heisst „keine Grenze" und ist eine bewusste Angabe, kein
    Vorgabewert: wer sie setzt, liest über die Lücke hinweg.
    """
    roh = os.environ.get("QUANTRACE_LAKE_START", "").strip()
    if not roh:
        return DEFAULT_LAKE_START
    if roh.lower() in {"none", "kein", "keine"}:
        return None
    try:
        return date.fromisoformat(roh)
    except ValueError:
        log.warning(
            "QUANTRACE_LAKE_START='%s' ist kein ISO-Datum — es gilt %s.",
            roh,
            DEFAULT_LAKE_START,
        )
        return DEFAULT_LAKE_START


def _ab_klausel(spalte: str = "date") -> str:
    """Die Untergrenze als SQL-Fragment, oder leer.

    Ein **expliziter** Filter auf der Partitionsspalte, kein Join-Prädikat:
    nur so überspringt DuckDB die Partitionen, statt sie zu lesen und dann zu
    verwerfen. Der Join in ``materialise`` hat ``date BETWEEN first AND last``
    schon — daraus lässt sich kein Pruning ableiten.
    """
    ab = lake_start()
    return "" if ab is None else f" AND {spalte} >= DATE '{ab.isoformat()}'"


def code_calendar(*, limit_days: int | None = None) -> pd.DataFrame:
    """Wann ist welcher Code im Lake zu sehen? Eine Zeile je (Code, Börse, Tag).

    Liest über DuckDB nur die drei Spalten, die für die Identität zählen —
    bei 30 Jahren × 26.000 Symbolen wäre alles andere ein Vielfaches an IO.

    ``limit_days`` schneidet auf die **ersten N Handelstage** zu. Gedacht zum
    Prototypen auf einem teilgeladenen Lake: gesampelt wird über ``date``, nie
    über Zeilen — ein halber Querschnitt wäre eine falsche Auskunft über die
    Breite eines Tages.

    **Ein leerer Lake ist eine Antwort, kein Fehler** — leerer Frame statt
    Ausnahme. DuckDB sieht das anders: ``read_parquet`` über ein Glob ohne
    Treffer wirft ``IOException``, und zwar *bevor* der Aufrufer sein
    ``if kalender.empty`` erreicht. Die Prüfung dagegen war damit toter Code,
    und `build_resolved.py` warf am 2026-08-12 einen Traceback, wo eine
    freundliche Zeile stehen sollte. Der LIST-Aufruf vorweg ist billig (einer,
    nicht einer pro Tag) und macht die Absicht wieder wahr.
    """
    if not storage.list_day_partitions(US_EQUITY_PREFIX):
        return pd.DataFrame(columns=["code", "exchange", "date", "close", "adjusted_close"])

    glob = _prices_glob()
    con = storage._duckdb_conn()
    try:
        bedingungen = ["code IS NOT NULL"]
        ab = lake_start()
        if ab is not None:
            bedingungen.append(f"date >= DATE '{ab.isoformat()}'")
        if limit_days:
            tage = con.execute(
                f"SELECT DISTINCT date FROM read_parquet('{glob}', hive_partitioning=true) "
                f"WHERE TRUE{_ab_klausel()} ORDER BY date LIMIT ?",
                [int(limit_days)],
            ).df()
            if tage.empty:
                return pd.DataFrame(columns=["code", "exchange", "date", "close", "adjusted_close"])
            bis = pd.to_datetime(tage["date"]).max().date()
            bedingungen.append(f"date <= DATE '{bis.isoformat()}'")

        # `close` und `adjusted_close` kommen mit, weil `segment_codes` sie
        # für den Niveaubruch braucht (Regel 3). Zwei float-Spalten sind der
        # Preis dafür, dass die pure Fassung dieselben Segmente liefert wie
        # `segments_from_lake` — ohne sie wären es zwei Wahrheiten.
        sql = (
            "SELECT code, "
            "COALESCE(NULLIF(TRIM(exchange_short_name), ''), 'US') AS exchange, "
            "date, max(close) AS close, max(adjusted_close) AS adjusted_close "
            f"FROM read_parquet('{glob}', hive_partitioning=true) "
            f"WHERE {' AND '.join(bedingungen)} "
            "GROUP BY 1, 2, 3 "
            "ORDER BY code, exchange, date"
        )
        df = con.execute(sql).df()
    except Exception as exc:  # noqa: BLE001
        # Zweiter Boden: die LIST-Prüfung oben deckt den leeren Lake ab, aber
        # ein Glob kann auch scheitern, wenn Partitionen zwischen LIST und
        # Query verschwinden — oder wenn eine Datei kaputt ist. Beides ist
        # „keine Karte baubar", nicht „Absturz".
        log.warning("Schicht 1 nicht lesbar: %s", exc)
        return pd.DataFrame(columns=["code", "exchange", "date", "close", "adjusted_close"])
    finally:
        con.close()
    if df.empty:
        return pd.DataFrame(columns=["code", "exchange", "date", "close", "adjusted_close"])
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def find_codes(codes: list[str], *, sample_days: int = 24) -> pd.DataFrame:
    """Kommen diese Codes in Schicht 1 vor — und wann?

    Die Frage, die vor jeder Architekturentscheidung steht: *deckt der Bulk
    überhaupt ab, was ich brauche?* Am 2026-08-12 war offen, ob der
    US-Querschnitt auch ETFs enthält oder nur Einzelaktien — davon hängt ab, ob
    Tiingo als zweite Quelle bleiben muss.

    Gelesen wird eine **Stichprobe** über das geladene Fenster, nicht alles:
    für ein Ja/Nein reichen zwei Dutzend Querschnitte, und ein voller Scan über
    7.700 Partitionen kostet Minuten für eine Antwort, die nach Sekunden
    feststeht.

    Returns
    -------
    DataFrame mit ``code``, ``n_tage`` (in der Stichprobe), ``first``, ``last``.
    Codes ohne Treffer erscheinen mit ``n_tage = 0`` — **die Zeile fehlt nicht**,
    denn „nicht gefunden" ist die eigentliche Auskunft.
    """
    gesucht = [c.strip().upper() for c in codes if c.strip()]
    if not gesucht:
        return pd.DataFrame(columns=["code", "n_tage", "first", "last"])

    tage = storage.list_day_partitions(US_EQUITY_PREFIX)
    leer = pd.DataFrame({"code": gesucht, "n_tage": 0, "first": None, "last": None})
    if not tage:
        return leer

    if len(tage) > sample_days:
        schritt = (len(tage) - 1) / (sample_days - 1)
        idx = sorted({round(i * schritt) for i in range(sample_days)})
        stichprobe = [tage[i] for i in idx]
    else:
        stichprobe = tage

    pfade = [
        storage.cache_path(f"{US_EQUITY_PREFIX}/date={t.isoformat()}/data.parquet")
        for t in stichprobe
    ]
    con = storage._duckdb_conn()
    try:
        platzhalter = ",".join(["?"] * len(pfade))
        code_platzhalter = ",".join(["?"] * len(gesucht))
        sql = (
            f"SELECT code, COUNT(*) AS n_tage, MIN(date) AS first, MAX(date) AS last "
            f"FROM read_parquet([{platzhalter}], union_by_name=true) "
            f"WHERE code IN ({code_platzhalter}) GROUP BY code"
        )
        treffer = con.execute(sql, [*pfade, *gesucht]).df()
    except Exception as exc:  # noqa: BLE001
        log.warning("Code-Suche nicht möglich: %s", exc)
        return leer
    finally:
        con.close()

    if treffer.empty:
        return leer
    # Nicht gefundene Codes bleiben mit 0 stehen — ein Ergebnis, kein Loch.
    zusammen = leer.merge(treffer, on="code", how="left", suffixes=("_leer", ""))
    zusammen["n_tage"] = zusammen["n_tage"].fillna(0).astype(int)
    return zusammen[["code", "n_tage", "first", "last"]]


def _niveaubruch(
    teil: pd.DataFrame,
    niveau_dekaden: float = DEFAULT_NIVEAU_DEKADEN,
    faktor_toleranz: float = DEFAULT_FAKTOR_TOLERANZ,
) -> set[int]:
    """Positionen, an denen die Reihe das **Instrument** wechselt, nicht den Kurs.

    Zwei Bedingungen, und die zweite ist die wichtigere:

    1. ``close`` springt gegenüber dem Vortag um mehr als ``niveau_dekaden``.
    2. Der Aktionsfaktor ``adjusted_close / close`` bewegt sich dabei **nicht**.

    Warum das echte Splits verschont, steht bei ``DEFAULT_FAKTOR_TOLERANZ``:
    ein Split springt in ``close`` und lässt ``adjusted_close`` stetig, also
    springt das Verhältnis gegenläufig mit. Ein Instrumentwechsel schreibt in
    beide Spalten denselben neuen Kurs.

    Fehlt eine der Kursspalten, gibt es kein Urteil — leere Menge, und die
    Lückenregel allein entscheidet. **Nicht** „dann eben kein Bruch": dieselbe
    Unterscheidung wie überall hier, fehlend ist nicht null.
    """
    if not {"close", "adjusted_close"} <= set(teil.columns) or len(teil) < 2:
        return set()

    close = pd.to_numeric(teil["close"], errors="coerce").to_numpy(dtype=float)
    adj = pd.to_numeric(teil["adjusted_close"], errors="coerce").to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        faktor = np.where((close > 0) & (adj > 0), adj / close, np.nan)
        d_close = np.log10(close[1:] / close[:-1])
        d_faktor = np.log10(faktor[1:] / faktor[:-1])

    kandidaten = (
        np.isfinite(d_close)
        & np.isfinite(d_faktor)
        & (np.abs(d_close) >= float(niveau_dekaden))
        & (np.abs(d_faktor) < float(faktor_toleranz))
    )
    if not kandidaten.any():
        return set()

    # **Ein Sprung ist erst ein Wechsel, wenn das neue Niveau hält.**
    #
    # Das ist die Unterscheidung, die #324 „Ausschlag gegen Stufe" nennt, und
    # sie fehlte hier zunächst — mit teurer Folge: ``DIC`` wechselt *täglich*
    # zwischen 0,67 und 30.000, also fand die Regel 160 Brüche und zerlegte
    # die Reihe in 160 Segmente. Über den ganzen Lake waren es 178 Codes mit
    # mehr als zwanzig Segmenten, ``AAK`` mit 1.218 (2026-09-08 gemessen).
    #
    # Ein Instrumentwechsel passiert **einmal**: davor das eine Papier, danach
    # das andere. Springt der Kurs am nächsten Tag zurück, war es kein Wechsel,
    # sondern eine kaputte Zeile — und die gehört ins Korrektur-Register
    # (`quantrace.befunde`), nicht in die Identität.
    #
    # Geprüft wird gegen den Median der folgenden ``MIN_NIVEAU_BARS`` Bars und
    # nicht gegen den nächsten einzelnen: bei einer Reihe, die alterniert, ist
    # schon der Nachbar wieder auf der anderen Seite, aber auch eine echte
    # Neunotierung hat einen zweiten Tag mit Ausreisser.
    close_ok = np.isfinite(close) & (close > 0)
    aus: set[int] = set()
    for i in np.flatnonzero(kandidaten):
        pos = int(i) + 1  # `d_close[i]` beschreibt den Schritt i → i+1
        alt_niveau, neu_niveau = close[pos - 1], close[pos]
        fenster = close[pos + 1 : pos + 1 + MIN_NIVEAU_BARS]
        maske = close_ok[pos + 1 : pos + 1 + MIN_NIVEAU_BARS]
        if maske.sum() < 2:
            # Zu kurz für ein Urteil — dann lieber nicht schneiden. Weglassen
            # statt erfinden, dieselbe Richtung wie überall hier.
            continue
        werte = fenster[maske]
        # **Springt der Kurs auf das alte Niveau zurück?** Gemessen wird je Bar,
        # welchem der beiden Niveaus er näher liegt — das ist symmetrisch und
        # kippt nicht mit der Sprungrichtung. Ein Vergleich gegen den Median des
        # Fensters wäre es nicht: bei einer alternierenden Reihe liegt der
        # zwischen den Niveaus, und der Sprung nach oben käme durch.
        zum_alten = np.abs(np.log10(werte / alt_niveau))
        zum_neuen = np.abs(np.log10(werte / neu_niveau))
        if int((zum_alten < zum_neuen).sum()) > 0:
            continue  # springt zurück — eine kaputte Zeile, kein Wechsel

        # **Und der Blick zurück.** Ohne ihn liest die Regel den *Rücksprung*
        # nach einem Ausschlag als Wechsel: bei `50 … 50, 0,02, 50 … 50` ist
        # der Schritt von 0,02 auf 50 vorwärts stabil, und die Reihe zerfiele
        # an der falschen Stelle. Ein Instrumentwechsel bringt ein Niveau, das
        # vorher **nicht** da war.
        davor = close[max(0, pos - 1 - MIN_NIVEAU_BARS) : pos - 1]
        davor_ok = close_ok[max(0, pos - 1 - MIN_NIVEAU_BARS) : pos - 1]
        if davor_ok.any():
            frueher = davor[davor_ok]
            schon_dagewesen = np.abs(np.log10(frueher / neu_niveau)) < float(
                niveau_dekaden
            ) / 2.0
            if bool(schon_dagewesen.any()):
                continue

        aus.add(pos)
    return aus


def segment_codes(
    calendar: pd.DataFrame,
    gap_trading_days: int = DEFAULT_GAP_TRADING_DAYS,
    *,
    niveau_dekaden: float = DEFAULT_NIVEAU_DEKADEN,
) -> list[Segment]:
    """Zerschneidet jeden Code an Lücken und an Niveaubrüchen.

    **Lücken** > ``gap_trading_days`` **Handelstagen**: gezählt werden die
    Tage, an denen der Lake *überhaupt* einen Querschnitt hat — nicht
    Kalendertage. Wo keine Partition liegt, hat auch niemand gehandelt, und die
    Abwesenheit eines Codes sagt dort nichts über ihn aus (siehe
    ``DEFAULT_GAP_TRADING_DAYS``).

    **Niveaubrüche**: ein Kurssprung um Grössenordnungen, bei dem der
    Aktionsfaktor stehenbleibt — siehe ``_niveaubruch``. Die Lückenregel
    allein sah ``PGD`` als ein Papier, obwohl der Ticker am 2012-06-18 von
    25,50 auf 17.640,30 wechselt, ohne einen Tag Pause. Diese Regel greift nur,
    wenn der Frame ``close`` und ``adjusted_close`` trägt.

    Die Tagesliste kommt aus dem Kalender selbst: er enthält jede (Code, Tag)-
    Kombination, seine eindeutigen Daten **sind** die Handelstage des Lakes.
    Ein zusätzlicher Parameter wäre eine zweite Quelle für dieselbe Auskunft.

    Pure Funktion über einen Frame mit ``code``/``exchange``/``date`` — damit
    ohne Lake testbar, und der BBBY-Fall lässt sich als Fixture schreiben.
    """
    if calendar.empty:
        return []

    df = calendar.sort_values(["code", "exchange", "date"]).reset_index(drop=True)
    rang = {d: i for i, d in enumerate(sorted(set(df["date"])))}
    out: list[Segment] = []

    grenze = int(gap_trading_days)
    for (code, exchange), teil in df.groupby(["code", "exchange"], sort=True):
        teil = teil.reset_index(drop=True)
        dates = list(teil["date"])
        nr = [rang[d] for d in dates]
        luecken = {p for p in range(1, len(dates)) if nr[p] - nr[p - 1] > grenze}
        out.extend(
            _zerschneide(
                str(code), str(exchange), dates, luecken | _niveaubruch(teil, niveau_dekaden)
            )
        )
    return out


def _zerschneide(
    code: str, exchange: str, dates: Sequence[date], schnitte: Iterable[int]
) -> list[Segment]:
    """Die Segmente **eines** Codes aus seinen Schnittpositionen.

    Geschnitten wird *vor* jeder Position in ``schnitte`` — dort beginnt das
    nächste Segment. Greifen Lückenregel und Niveaubruch an derselben Stelle,
    ist es **ein** Schnitt.

    Gemeinsam für ``segment_codes`` und ``segments_from_lake`` (#340): bis dahin
    rechnete der Vollscan die Schnitte in SQL nach — mit einer Regel, die hinter
    der pandas-Fassung zurückblieb.
    """
    grenzen = [0, *sorted({p for p in schnitte if 0 < p < len(dates)}), len(dates)]
    return [
        Segment(code, exchange, i + 1, _als_datum(dates[a]), _als_datum(dates[b - 1]), b - a)
        for i, (a, b) in enumerate(zip(grenzen, grenzen[1:], strict=False))
    ]


def _als_datum(wert) -> date:
    """``datetime64`` aus dem Vollscan oder ``date`` aus dem Kalender — als ``date``."""
    return wert if type(wert) is date else pd.Timestamp(wert).date()


def segments_from_lake(
    *,
    gap_trading_days: int = DEFAULT_GAP_TRADING_DAYS,
    limit_days: int | None = None,
    niveau_dekaden: float = DEFAULT_NIVEAU_DEKADEN,
    melde: Callable[[str], None] | None = None,
) -> list[Segment]:
    """Dieselben Segmente wie ``segment_codes``, aber ohne den Kalender im RAM.

    **Warum es die zweite Fassung gibt.** ``code_calendar`` gibt eine Zeile je
    (Code, Börse, Tag) zurück — am 2026-08-12 waren das **19,6 Millionen**
    Zeilen für sechs Jahre Historie, und der volle Zeitraum wird ein Vielfaches
    davon. In pandas sind das Gigabytes für eine Frage, deren Antwort
    fünfstellig ist: *wo sind die Lücken?*

    Die Segmentgrenzen rechnet DuckDB mit zwei Fensterfunktionen aus und gibt
    nur sie zurück — Größenordnung 10⁴ Zeilen statt 10⁷.

    ``segment_codes`` bleibt: es ist die pure Fassung über einen Frame, an der
    die Regeln testbar sind (der BBBY-Fall als Fixture). Dass beide dasselbe
    liefern, prüft ``tests/test_resolve_zwei_fassungen.py`` gegen einen echten
    kleinen Lake — zwei Implementierungen ohne Gleichheitsbeweis wären zwei
    Wahrheiten.

    **Genau das ist passiert (#340).** Bis 2026-09-13 stand die
    Niveaubruch-Regel hier als eigene SQL-Fassung, und der Fix aus `132823c`
    („das neue Niveau muss halten") landete nur in ``_niveaubruch``. Der
    angebliche Gleichheitstest enthielt keine alternierende Reihe. Seitdem
    markiert SQL nur **Kandidaten**, und entschieden wird in ``_niveaubruch`` —
    eine Regel, eine Stelle.

    **Zwei Abfragen, nicht eine.** Die erste Fassung des Fixes gab die
    Kursreihen der Kandidaten-Codes gleich in derselben Abfrage mit
    (`list(close ORDER BY date)`). Dafür mussten Kurs, Faktor und Tagesnummer
    für *alle* ~100 Mio. Zeilen durch beide Fensteroperatoren, dazu kam ein
    drittes Fenster. Am 2026-09-13 gegen den echten Lake: nach 3 h 9 min und
    161 GB Auslagerung abgebrochen, wo der alte Aufbau eine Stunde brauchte.
    Jetzt bleibt die erste Abfrage so schmal wie vorher, und die zweite liest
    nur die Zeilen der Kandidaten-Codes.

    ``melde`` bekommt je Phase eine Zeile (Dauer, Mengen) — der Vollscan läuft
    sonst stundenlang ohne jedes Lebenszeichen.
    """
    def _sag(text: str) -> None:
        if melde is not None:
            melde(text)

    if not storage.list_day_partitions(US_EQUITY_PREFIX):
        return []

    glob = _prices_glob()
    con = storage._duckdb_conn()
    try:
        bis_klausel = _ab_klausel().lstrip()
        if limit_days:
            tage = con.execute(
                f"SELECT DISTINCT date FROM read_parquet('{glob}', hive_partitioning=true) "
                f"WHERE TRUE{_ab_klausel()} ORDER BY date LIMIT ?",
                [int(limit_days)],
            ).df()
            if tage.empty:
                return []
            bis = pd.to_datetime(tage["date"]).max().date()
            bis_klausel += f" AND date <= DATE '{bis.isoformat()}'"

        # `GROUP BY` im ersten Schritt, weil ein Tag denselben Code zweimal
        # tragen kann (zwei Handelsplätze, doppelte Zeile im Feed). Ohne das
        # zählte `n_bars` Duplikate mit, und die Lückenrechnung sähe eine
        # Differenz von 0 Tagen.
        #
        # `lake_tage` nummeriert die Tage, an denen der Lake überhaupt einen
        # Querschnitt hat. Die Lücke wird gegen diese Nummer gemessen, nicht
        # gegen das Kalenderdatum — sonst zählt ein Loch im Lake als
        # Besitzerwechsel (siehe `DEFAULT_GAP_TRADING_DAYS`).
        sql = f"""
            WITH quelle AS (
                SELECT code,
                       COALESCE(NULLIF(TRIM(exchange_short_name), ''), 'US') AS exchange,
                       date,
                       -- `max`, weil dieselbe (Code, Tag)-Kombination zweimal
                       -- im Feed stehen kann — dieselbe Aggregation wie oben,
                       -- damit die Kurse zur Zeile passen, die `GROUP BY`
                       -- übrig lässt.
                       max(close) AS close,
                       max(adjusted_close) AS adj
                FROM read_parquet('{glob}', hive_partitioning=true)
                WHERE code IS NOT NULL {bis_klausel}
                GROUP BY 1, 2, 3
            ),
            lake_tage AS (
                SELECT date, row_number() OVER (ORDER BY date) AS tag_nr
                FROM (SELECT DISTINCT date FROM quelle)
            ),
            tage AS (
                SELECT q.code, q.exchange, q.date, q.close, q.adj, l.tag_nr
                FROM quelle q JOIN lake_tage l ON q.date = l.date
            ),
            markiert AS (
                SELECT code, exchange, date,
                       -- Regel 1: eine lange Lücke.
                       CASE WHEN tag_nr - lag(tag_nr) OVER w > {int(gap_trading_days)}
                            THEN 1 ELSE 0 END AS luecke,
                       -- Regel 3, **nur als Kandidat**: der Kurs springt um
                       -- Grössenordnungen, und der Aktionsfaktor
                       -- `adjusted_close / close` steht dabei still. Ob daraus
                       -- ein Schnitt wird, entscheidet `_niveaubruch` — dort
                       -- stehen die Bedingungen, die sich in SQL nicht
                       -- vernünftig schreiben lassen (hält das neue Niveau?
                       -- war es schon da?). Bis #340 schnitt dieser Ausdruck
                       -- selbst, und `AAK` zerfiel in 1.218 Segmente.
                       CASE WHEN close > 0 AND adj > 0
                                 AND lag(close) OVER w > 0
                                 AND lag(adj) OVER w > 0
                                 AND abs(log10(close / lag(close) OVER w))
                                     >= {float(niveau_dekaden)}
                                 AND abs(log10(
                                         (adj / close)
                                         / (lag(adj) OVER w / lag(close) OVER w)
                                     )) < {float(DEFAULT_FAKTOR_TOLERANZ)}
                            THEN 1 ELSE 0 END AS kandidat
                FROM tage
                WINDOW w AS (PARTITION BY code, exchange ORDER BY date)
            ),
            nummeriert AS (
                SELECT code, exchange, date, kandidat,
                       SUM(luecke) OVER (
                           PARTITION BY code, exchange ORDER BY date
                           ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                       ) AS segment
                FROM markiert
            )
            SELECT code, exchange, segment,
                   min(date) AS first, max(date) AS last, count(*) AS n_bars,
                   max(kandidat) AS kandidat
            FROM nummeriert
            GROUP BY code, exchange, segment
            ORDER BY code, exchange, segment
        """
        t0 = time.monotonic()
        df = con.execute(sql).df()
        _sag(
            f"  Segmentgrenzen: {len(df):,} Lückensegmente in "
            f"{(time.monotonic() - t0) / 60:.1f} min".replace(",", ".")
        )
        if df.empty:
            return []

        # **Zweite Abfrage: nur die Codes mit Niveau-Kandidaten.** Registriert
        # als Tabelle und gejoint statt als `IN (…)`-Liste — es können einige
        # tausend sein.
        kandidaten = df.loc[df["kandidat"] == 1, ["code", "exchange"]].drop_duplicates()
        reihen = pd.DataFrame(columns=["code", "exchange", "date", "close", "adjusted_close"])
        if not kandidaten.empty:
            t0 = time.monotonic()
            con.register("kandidaten", kandidaten)
            reihen = con.execute(
                f"""
                SELECT p.code,
                       COALESCE(NULLIF(TRIM(p.exchange_short_name), ''), 'US') AS exchange,
                       p.date,
                       max(p.close) AS close,
                       max(p.adjusted_close) AS adjusted_close
                FROM read_parquet('{glob}', hive_partitioning=true) p
                JOIN kandidaten k
                  ON p.code = k.code
                 AND COALESCE(NULLIF(TRIM(p.exchange_short_name), ''), 'US') = k.exchange
                WHERE p.code IS NOT NULL {bis_klausel}
                GROUP BY 1, 2, 3
                ORDER BY 1, 2, 3
                """
            ).df()
            # **Schmal halten.** Am 2026-09-13 aus der alten Karte geschätzt:
            # ~4.900 Codes mit ~11,6 Mio. Zeilen. Als Python-Strings und
            # `date`-Objekte wären das mehrere GB; als Kategorie und
            # `datetime64` ein Bruchteil.
            reihen["code"] = reihen["code"].astype("category")
            reihen["exchange"] = reihen["exchange"].astype("category")
            reihen["date"] = pd.to_datetime(reihen["date"])
            _sag(
                f"  Niveau-Kandidaten: {len(kandidaten):,} Codes, {len(reihen):,} Zeilen "
                f"nachgelesen in {(time.monotonic() - t0) / 60:.1f} min".replace(",", ".")
            )
    finally:
        con.close()

    t0 = time.monotonic()
    out, n_niveau = _segmente_zusammensetzen(df, reihen, niveau_dekaden)
    if not reihen.empty:
        _sag(
            f"  Niveaubruch entschieden: {n_niveau:,} Schnitte bestätigt in "
            f"{time.monotonic() - t0:.0f} s".replace(",", ".")
        )
    return out


def _segmente_zusammensetzen(
    grenzen_df: pd.DataFrame, reihen: pd.DataFrame, niveau_dekaden: float
) -> tuple[list[Segment], int]:
    """Aus beiden Abfragen des Vollscans die Segmente — ohne Lake testbar.

    ``grenzen_df`` ist die erste Abfrage (je Lückensegment ``first``, ``last``,
    ``n_bars``, ``kandidat``), ``reihen`` die zweite (Kurse der Codes mit
    Kandidaten). Gibt die Segmente und die Zahl der bestätigten Niveauschnitte
    zurück.

    Eigene Funktion, weil sie auf dem echten Lake ~11,6 Mio. Zeilen verarbeitet
    und das messbar sein soll, ohne eine Stunde zu scannen.
    """
    df = grenzen_df.copy()
    df["first"] = pd.to_datetime(df["first"]).dt.date
    df["last"] = pd.to_datetime(df["last"]).dt.date
    kandidaten = df.loc[df["kandidat"] == 1, ["code", "exchange"]].drop_duplicates()
    mit_kandidat = set(zip(kandidaten["code"], kandidaten["exchange"], strict=True))

    out: list[Segment] = []
    for r in df.itertuples(index=False):
        if (r.code, r.exchange) in mit_kandidat:
            continue
        out.append(
            Segment(
                code=str(r.code),
                exchange=str(r.exchange),
                # `segment` zählt ab 0, `Segment.index` ab 1 — dieselbe
                # Konvention wie `segment_codes`, sonst hießen dieselben
                # Segmente in beiden Fassungen anders (`…s1` vs. `…s0`).
                index=int(r.segment) + 1,
                first=r.first,
                last=r.last,
                n_bars=int(r.n_bars),
            )
        )
    if not mit_kandidat:
        return out, 0

    # **Codes mit Niveau-Kandidaten: dieselbe Entscheidung wie `segment_codes`.**
    # Die ganze Reihe geht an `_niveaubruch`, weil die Regel über Lücken hinweg
    # vor- und zurückblickt — genau wie in der pandas-Fassung. Die Lückenschnitte
    # kommen aus der ersten Abfrage; dass beide Abfragen dieselben Zeilen sahen,
    # wird geprüft statt angenommen.
    ist_kandidat = [
        (c, e) in mit_kandidat for c, e in zip(df["code"], df["exchange"], strict=True)
    ]
    grenzen_je_code = {
        (str(c), str(e)): teil.sort_values("segment")
        for (c, e), teil in df[ist_kandidat].groupby(["code", "exchange"], sort=False)
    }
    gesehen: set[tuple[str, str]] = set()
    n_niveau = 0
    for (code, exchange), teil in reihen.groupby(
        ["code", "exchange"], sort=False, observed=True
    ):
        schluessel = (str(code), str(exchange))
        gesehen.add(schluessel)
        teil = teil.reset_index(drop=True)
        dates = teil["date"].to_numpy()
        grenzen = grenzen_je_code[schluessel]

        luecken: set[int] = set()
        pos = 0
        for g in grenzen.itertuples(index=False):
            ende = pos + int(g.n_bars)
            if (
                ende > len(dates)
                or _als_datum(dates[pos]) != g.first
                or _als_datum(dates[ende - 1]) != g.last
            ):
                raise RuntimeError(
                    f"Schicht 1 hat sich zwischen den beiden Abfragen verändert: {code} "
                    f"Segment {int(g.segment) + 1} erwartet {int(g.n_bars)} Bars "
                    f"{g.first} … {g.last}. Läuft ein Ladelauf? Karte nicht geschrieben."
                )
            if pos:
                luecken.add(pos)
            pos = ende
        if pos != len(dates):
            raise RuntimeError(
                f"Schicht 1 hat sich zwischen den beiden Abfragen verändert: {code} "
                f"trägt {len(dates)} Zeilen, die Segmentgrenzen {pos}. Karte nicht geschrieben."
            )

        niveau = _niveaubruch(teil, niveau_dekaden)
        n_niveau += len(niveau - luecken)
        out.extend(_zerschneide(schluessel[0], schluessel[1], dates, luecken | niveau))

    fehlend = mit_kandidat - gesehen
    if fehlend:
        raise RuntimeError(
            f"{len(fehlend)} Kandidaten-Codes ohne Zeilen in der zweiten Abfrage "
            f"(z. B. {sorted(fehlend)[:3]}). Karte nicht geschrieben."
        )

    out.sort(key=lambda s: (s.code, s.exchange, s.index))
    return out, n_niveau


def _isin_candidate(code: str) -> str | None:
    """ISIN aus der geprüften Karte — nur wenn sie eine ISIN *ist*."""
    raw = load_instrument_map().get(code.strip().upper())
    if not raw:
        return None
    try:
        isin = normalise_isin(raw)
    except ValueError:
        return None
    return isin if isin_checksum_ok(isin) else None


def segments_incremental(
    vorhandene: Sequence[Segment],
    *,
    gap_trading_days: int = DEFAULT_GAP_TRADING_DAYS,
) -> tuple[list[Segment], list[date]]:
    """Segmente fortschreiben, statt den ganzen Lake neu zu lesen (#313).

    **Warum das geht.** Die Tagesnummerierung läuft aufsteigend nach Datum.
    Kommen hinten Tage dazu, ändert sich für alle älteren nichts: die Nummern
    bleiben, die Lücken bleiben, die Schnitte bleiben. Nur zwei Fälle:

    * Ein Code taucht in den neuen Tagen auf → sein letztes Segment wächst,
      oder es beginnt ein neues, falls die Lücke die Schwelle überschritten hat.
    * Ein Code taucht nicht auf → unverändert. Eine Lücke wird erst dann zum
      Schnitt, wenn der Code **wieder** erscheint; tut er das nie, endet sein
      Segment ohnehin dort.

    **Was hier NICHT passiert, und das ist der Grund, warum es sicher ist.**
    ``min_segment_bars`` und die Frage, ob ein Segment „bis an die Front reicht",
    wirken randabhängig — sie ändern ihre Antwort, wenn die Front weiterwandert.
    Beide sitzen aber in ``build_identity_map``, und die läuft über die
    **vollständige** Segmentliste, also auch inkrementell über alles. Sie
    bewertet jedes Mal neu. Fortgeschrieben wird nur die Segmentierung.

    **Niveaubrüche kennt die Fortschreibung nicht** (#340) — und das ist eine
    Grenze der Form, keine Nachlässigkeit. Ob ein Sprung ein Wechsel ist,
    entscheidet ``_niveaubruch`` erst mit ``MIN_NIVEAU_BARS`` Bars *danach*: ein
    Sprung kurz vor dem alten Stand war damals „zu kurz für ein Urteil" und
    wäre es heute nicht mehr. Die Fortschreibung müsste also schon geschriebene
    Segmente nachträglich schneiden. Wer Instrumentwechsel ohne Lücke erkennen
    will, braucht den Vollscan; ``test_resolve_inkrementell`` hält die
    Abweichung als ``xfail`` fest.

    **Die Bezugsgröße der Lücken sind Lake-Handelstage**, nicht Kalendertage und
    nicht Partitionen: ein leeres Parquet ist eine Partition ohne Handelstag.
    Deshalb wird die Tagesliste mitgeführt (`write_lake_days`) statt aus dem
    Verzeichnis abgeleitet — sonst misst der inkrementelle Lauf andere Lücken
    als der Vollscan, und die Karten liefen auseinander.

    Returns
    -------
    (segmente, alle_handelstage)
        Beides gehört zusammen geschrieben: die Tagesliste ist der Zustand, den
        der nächste inkrementelle Lauf braucht.
    """
    alte_tage = read_lake_days()
    if alte_tage is None:
        # Einmalig nachholen. Kostet einen Durchlauf über **eine** Spalte —
        # spürbar, aber ein Bruchteil der Segmentierung, und nur beim ersten Mal.
        log.info("Keine Handelstagsliste im Lake — wird einmalig erhoben.")
        alte_tage = lake_trading_days()
        if not alte_tage:
            return list(vorhandene), []

    stand = max(alte_tage)

    # **Selbstheilung gegen auseinandergelaufenen Zustand.** Tagesliste und
    # Karte gehören zusammen geschrieben. Ist die Liste älter als die Karte —
    # etwa nach einem Vollscan, der sie nicht mitgeschrieben hat —, würden die
    # Tage dazwischen ein zweites Mal gezählt und `n_bars` liefe hoch. Lieber
    # einmal teuer neu erheben als still falsch fortschreiben.
    karten_stand = max((s.last for s in vorhandene), default=None)
    if karten_stand is not None and karten_stand > stand:
        log.warning(
            "Handelstagsliste (%s) ist älter als die Karte (%s) — wird neu erhoben.",
            stand,
            karten_stand,
        )
        alte_tage = lake_trading_days()
        if not alte_tage:
            return list(vorhandene), []
        stand = max(alte_tage)

    offen = [t for t in storage.list_day_partitions(US_EQUITY_PREFIX) if t > stand]
    if not offen:
        return list(vorhandene), alte_tage

    pfade = [
        storage.cache_path(f"{US_EQUITY_PREFIX}/date={t.isoformat()}/data.parquet") for t in offen
    ]
    con = storage._duckdb_conn()
    try:
        platzhalter = ",".join(["?"] * len(pfade))
        neu_df = con.execute(
            f"""
            SELECT code,
                   COALESCE(NULLIF(TRIM(exchange_short_name), ''), 'US') AS exchange,
                   date
            FROM read_parquet([{platzhalter}], union_by_name=true, hive_partitioning=true)
            WHERE code IS NOT NULL
            GROUP BY 1, 2, 3
            ORDER BY 1, 2, 3
            """,
            pfade,
        ).df()
    finally:
        con.close()

    if neu_df.empty:
        return list(vorhandene), alte_tage

    neu_df["date"] = pd.to_datetime(neu_df["date"]).dt.date
    neue_tage = sorted(set(neu_df["date"]))
    alle_tage = alte_tage + [t for t in neue_tage if t > stand]
    rang = {t: i for i, t in enumerate(alle_tage)}

    # Letztes Segment und höchster Index je (Code, Börse).
    letztes: dict[tuple[str, str], Segment] = {}
    hoechster: dict[tuple[str, str], int] = {}
    for s in vorhandene:
        schluessel = (s.code, s.exchange)
        hoechster[schluessel] = max(hoechster.get(schluessel, 0), s.index)
        if schluessel not in letztes or s.last > letztes[schluessel].last:
            letztes[schluessel] = s

    geaendert: dict[int, Segment] = {}  # id(alt) → neu
    zusaetzlich: list[Segment] = []

    for (code, exchange), teil in neu_df.groupby(["code", "exchange"], sort=True):
        schluessel = (str(code), str(exchange))
        tage = sorted(teil["date"])
        vorheriges = letztes.get(schluessel)
        naechster_index = hoechster.get(schluessel, 0) + 1

        # Anschluss an das bestehende Segment prüfen.
        offen_seg: Segment | None = None
        start = 0
        if vorheriges is not None and rang[tage[0]] - rang[vorheriges.last] <= gap_trading_days:
            offen_seg = vorheriges
        if offen_seg is None:
            offen_seg = Segment(schluessel[0], schluessel[1], naechster_index, tage[0], tage[0], 1)
            naechster_index += 1
            start = 1
            zusaetzlich.append(offen_seg)
            neu_start, neu_last, neu_bars = offen_seg.first, offen_seg.last, offen_seg.n_bars
        else:
            neu_start, neu_last, neu_bars = offen_seg.first, offen_seg.last, offen_seg.n_bars

        vorheriger_tag = neu_last
        for t in tage[start:]:
            if rang[t] - rang[vorheriger_tag] > gap_trading_days:
                fertig = Segment(
                    schluessel[0], schluessel[1], offen_seg.index, neu_start, neu_last, neu_bars
                )
                if offen_seg in zusaetzlich:
                    zusaetzlich[zusaetzlich.index(offen_seg)] = fertig
                else:
                    geaendert[id(offen_seg)] = fertig
                offen_seg = Segment(schluessel[0], schluessel[1], naechster_index, t, t, 1)
                naechster_index += 1
                zusaetzlich.append(offen_seg)
                neu_start, neu_last, neu_bars = t, t, 1
            else:
                neu_last, neu_bars = t, neu_bars + 1
            vorheriger_tag = t

        fertig = Segment(
            schluessel[0], schluessel[1], offen_seg.index, neu_start, neu_last, neu_bars
        )
        if offen_seg in zusaetzlich:
            zusaetzlich[zusaetzlich.index(offen_seg)] = fertig
        else:
            geaendert[id(offen_seg)] = fertig

    ergebnis = [geaendert.get(id(s), s) for s in vorhandene] + zusaetzlich
    ergebnis.sort(key=lambda s: (s.code, s.exchange, s.index))
    return ergebnis, alle_tage


def segments_from_manifest(manifest: pd.DataFrame | None = None) -> list[Segment]:
    """Die Segmente aus der geschriebenen Karte zurücklesen.

    Der Einstieg für den inkrementellen Aufbau: was gestern galt, steht im
    Manifest — Code, Börse, Segmentnummer, Fenster und Bar-Zahl.
    """
    df = read_manifest() if manifest is None else manifest
    if df.empty:
        return []
    # **Die Nummer steht in der Spalte, nicht im Schlüssel.** Sie aus
    # `code.ACL.US.s2` zu parsen sähe naheliegend aus und wäre falsch: ein
    # Instrument mit belegter ISIN heisst `isin.US78462F1030` und trägt gar
    # keine Nummer im Namen. Zwei Segmente eines solchen Codes kämen beide als
    # `1` zurück, der nächste inkrementelle Lauf zählte falsch weiter, und die
    # Karte liefe auseinander — unsichtbar, weil beide Zeilen plausibel aussehen.
    return [
        Segment(
            code=str(r.code),
            exchange=str(r.exchange),
            index=int(r.segment),
            first=r.first,
            last=r.last,
            n_bars=int(r.n_bars),
        )
        for r in df.itertuples(index=False)
    ]


def build_identity_map(
    calendar: pd.DataFrame | None = None,
    *,
    segments: list[Segment] | None = None,
    gap_trading_days: int = DEFAULT_GAP_TRADING_DAYS,
    active_tolerance_days: int = DEFAULT_ACTIVE_TOLERANCE_DAYS,
    min_segment_bars: int = DEFAULT_MIN_SEGMENT_BARS,
) -> IdentityMap:
    """Segmente + Schlüssel + Herkunft. Das Herzstück der Schicht.

    Die ISIN wird **nur** an ein Segment vergeben, das bis ans Ende des
    geladenen Fensters reicht. Alles davor ist historisch: die Karte kennt den
    heutigen Inhaber des Codes, nicht den damaligen.

    Abgelöst ist ein Segment nur durch einen Nachfolger, der entweder
    ``min_segment_bars`` Bars trägt oder bis an die Front reicht (siehe
    ``DEFAULT_MIN_SEGMENT_BARS``). Ein einzelner, längst beendeter
    Tagesquerschnitt hinter einer fünfzehnjährigen Historie ist kein
    Besitzerwechsel, sondern ein Zombie-Ticker — und würde die echte Reihe
    grundlos als „abgelöst" abstempeln.

    ``segments`` überspringt den Kalender-Schritt — der Weg für den echten
    Lake, wo ``segments_from_lake`` die Grenzen in DuckDB rechnet, statt 19,6
    Mio Code-Tage in den Speicher zu holen. ``calendar`` bleibt der Weg für
    Tests und kleine Frames.
    """
    if segments is None:
        if calendar is None:
            raise ValueError("build_identity_map braucht `calendar` oder `segments`.")
        segments = segment_codes(calendar, gap_trading_days=gap_trading_days)
    if not segments:
        return IdentityMap(rows=[], gap_trading_days=gap_trading_days)

    lake_last = max(s.last for s in segments)
    lake_first = min(s.first for s in segments)
    aktiv_ab = lake_last - timedelta(days=int(active_tolerance_days))

    # Bis zu welchem Index hat der Code ein **substanzielles** Segment? Nur so
    # lässt sich sagen, ob ein Segment von einem späteren abgelöst wurde — und
    # ein beendeter Stummel dahinter löst nichts ab, er beweist nur, dass der
    # Feed den Code an einem Tag noch einmal geführt hat. Reicht das kurze
    # Segment dagegen bis an die Front, bleibt es zählend: dort sieht eine echte
    # Neunotierung genauso aus (siehe DEFAULT_MIN_SEGMENT_BARS).
    letzte: dict[tuple[str, str], int] = {}
    for s in segments:
        if s.n_bars < min_segment_bars and s.last < aktiv_ab:
            continue
        key = (s.code, s.exchange)
        letzte[key] = max(letzte.get(key, 0), s.index)

    rows: list[dict] = []
    for s in segments:
        superseded = s.index < letzte.get((s.code, s.exchange), 0)
        active = s.last >= aktiv_ab
        isin = None
        if active and not superseded:
            isin = _isin_candidate(s.code)

        if isin:
            instrument = f"isin.{isin}"
            quelle = "isin"
        else:
            instrument = s.synthetic_key
            quelle = "synthetic"

        rows.append(
            {
                "instrument": instrument,
                "code": s.code,
                "exchange": s.exchange,
                "segment": s.index,
                "identity_source": quelle,
                "isin": isin,
                "first": s.first,
                "last": s.last,
                "n_bars": s.n_bars,
                "superseded": superseded,
                "active": active,
            }
        )

    # Zwei Segmente dürfen nie denselben Schlüssel bekommen. Passieren kann das
    # nur, wenn die Karte zwei aktive Codes auf dieselbe ISIN zeigt (Zweit-
    # notierung, oder ein Fehler in der Karte). Beide dann synthetisch zu
    # führen ist die konservative Auflösung: lieber zwei getrennte Reihen als
    # eine stillschweigend verschmolzene.
    zaehler: dict[str, int] = {}
    for r in rows:
        zaehler[r["instrument"]] = zaehler.get(r["instrument"], 0) + 1
    for r in rows:
        if zaehler[r["instrument"]] > 1 and r["identity_source"] == "isin":
            log.warning(
                "ISIN %s ist mehreren aktiven Codes zugeordnet — %s wird synthetisch geführt.",
                r["isin"],
                r["code"],
            )
            r["instrument"] = Segment(
                r["code"], r["exchange"], r["segment"], r["first"], r["last"], r["n_bars"]
            ).synthetic_key
            r["identity_source"] = "synthetic"
            r["isin"] = None

    return IdentityMap(
        rows=rows,
        lake_first=lake_first,
        lake_last=lake_last,
        gap_trading_days=gap_trading_days,
        min_segment_bars=min_segment_bars,
    )


#: Eine Marktseite liest die Karte sonst vier Mal (Detail, Profil zweimal,
#: Chart). Sie ändert sich nur bei einem Rebuild — sechzig Sekunden reichen.
_MANIFEST_TTL_S = 60.0


def _lake_cache_s(default: float) -> float:
    """``QUANTRACE_LAKE_CACHE_S`` überschreibt beide TTLs (Karte, Schlüsselliste).

    Die API setzt es hoch (`api/main.py`): der Lake ist eingefroren, und jede
    Erneuerung kostet den 512-MB-Dyno einen Parquet-Download bzw. ~26
    LIST-Aufrufe gegen R2. Nightly und Loader bleiben bei den Defaults.
    """
    roh = os.environ.get("QUANTRACE_LAKE_CACHE_S", "").strip()
    try:
        return float(roh) if roh else default
    except ValueError:
        return default
#: (pfad, monotonic-ts, frame). Der Pfad ist der Schlüssel: Tests und Prod
#: zeigen auf verschiedene Lakes, und ein Cache ohne ihn würde die eine
#: Welt als die andere ausgeben.
_manifest_memo: tuple[str, float, pd.DataFrame] | None = None


def _drop_manifest_cache() -> None:
    global _manifest_memo
    _manifest_memo = None


def _manifest_cache_key(path: str) -> str:
    """Absolut, sonst teilen lokale Tests denselben Relativpfad über ``chdir``."""
    if path.startswith("s3://"):
        return path
    return str(Path(path).resolve())


def write_manifest(imap: IdentityMap) -> str:
    """Schreibt die Karte als eine Parquet-Datei in den Lake."""
    path = storage.cache_path(MANIFEST_PATH)
    storage.write_parquet(imap.to_frame(), path)
    _drop_manifest_cache()
    return path


def write_lake_days(tage: Sequence[date]) -> str:
    """Die Handelstage des Lakes festhalten — die Bezugsgröße der Lücken.

    Ohne sie kann ein inkrementeller Aufbau die Lücken nicht so messen wie ein
    Vollscan: der zählt Tage, an denen *irgendein* Code handelte, und die
    Partitionsliste enthält auch leere Tage.
    """
    path = storage.cache_path(LAKE_DAYS_PATH)
    storage.write_parquet(pd.DataFrame({"date": sorted(set(tage))}), path)
    return path


def read_lake_days() -> list[date] | None:
    """Die festgehaltenen Handelstage, oder ``None``, wenn es sie nicht gibt."""
    path = storage.cache_path(LAKE_DAYS_PATH)
    if not storage.exists(path):
        return None
    df = storage.read_parquet(path)
    if df.empty:
        return []
    return sorted(pd.to_datetime(df["date"]).dt.date)


#: Bis wohin die Kursdateien geschrieben sind — der Zustand fuer den
#: inkrementellen Materialisierungslauf (#315). Neben ``LAKE_DAYS_PATH``, weil
#: es eine andere Frage beantwortet: jener sagt, was Schicht 1 haelt, dieser,
#: was Schicht 2 davon schon abgeschrieben hat.
MATERIALISED_THROUGH_PATH = f"{RESOLVED_PREFIX}/_materialised_through.parquet"


def write_materialised_through(tag: date) -> str:
    """Festhalten, bis zu welchem Tag die Kursdateien geschrieben sind.

    **Erst nach dem Schreiben aufrufen.** Ein Marker, der vor dem Lauf gesetzt
    wird, ueberlebt dessen Absturz — und der naechste Lauf haelt dann fuer
    erledigt, was nie geschrieben wurde. Genau die Sorte Luecke, die der
    naechtliche Abgleich spaeter als Bruch meldet, ohne dass jemand die
    Ursache kennt.
    """
    path = storage.cache_path(MATERIALISED_THROUGH_PATH)
    storage.write_parquet(pd.DataFrame({"date": [tag]}), path)
    return path


def read_materialised_through() -> date | None:
    """Der Marker, oder ``None`` — dann muss vollstaendig geschrieben werden."""
    path = storage.cache_path(MATERIALISED_THROUGH_PATH)
    if not storage.exists(path):
        return None
    df = storage.read_parquet(path)
    if df.empty:
        return None
    return pd.to_datetime(df["date"]).max().date()


def drop_materialised_through() -> None:
    """Den Marker verwerfen — nach einem Kartenneubau.

    Ein Vollscan kann Instrument-Schluessel verschieben (ein Segment mehr, ein
    Kuerzel neu geteilt). Die bestehenden Kursdateien gehoeren dann teilweise
    zu Schluesseln, die es nicht mehr gibt, und ein inkrementeller Lauf
    schriebe die neuen nie. Nach einem Vollscan gilt deshalb: alles neu.
    """
    path = storage.cache_path(MATERIALISED_THROUGH_PATH)
    if storage.exists(path):
        storage.delete_tree(path)


def codes_ab(tag: date) -> set[tuple[str, str]]:
    """(Code, Boerse) mit mindestens einer Zeile ab ``tag`` — ein kleiner Scan.

    Der Punkt der ganzen Uebung: statt alle 5.845 Tagespartitionen zu lesen,
    liest diese Abfrage nur die seit dem letzten Lauf dazugekommenen. Am
    2026-09-02 gemessen kostete `materialise` 884 s Fixkosten fuer den
    Vollscan plus 0,645 s je Instrument — die Fixkosten bleiben, aber die
    2.027 Instrumente schrumpfen auf die ~922, die ueberhaupt noch handeln.
    """
    tage = [t for t in storage.list_day_partitions(US_EQUITY_PREFIX) if t >= tag]
    if not tage:
        return set()
    pfade = [storage.cache_path(f"{US_EQUITY_PREFIX}/date={t.isoformat()}/*.parquet") for t in tage]
    platzhalter = ",".join(["?"] * len(pfade))
    con = storage._duckdb_conn()
    try:
        df = con.execute(
            f"""
            SELECT DISTINCT
                upper(code) AS code,
                upper(COALESCE(NULLIF(TRIM(exchange_short_name), ''), 'US')) AS exchange
            FROM read_parquet([{platzhalter}], union_by_name=true)
            WHERE code IS NOT NULL
            """,
            pfade,
        ).df()
    finally:
        con.close()
    return {(str(r.code), str(r.exchange)) for r in df.itertuples()}


def lake_trading_days(*, nach: date | None = None) -> list[date]:
    """Tage mit mindestens einer Kurszeile — optional nur nach ``nach``.

    Eine Spalte, ein Durchlauf. Deutlich billiger als die Segmentierung, aber
    nicht gratis: über den vollen Lake liest es jede Partition einmal an.
    """
    if not storage.list_day_partitions(US_EQUITY_PREFIX):
        return []
    glob = _prices_glob()
    con = storage._duckdb_conn()
    try:
        wo = f"WHERE code IS NOT NULL{_ab_klausel()}"
        if nach is not None:
            wo += f" AND date > DATE '{nach.isoformat()}'"
        df = con.execute(
            f"SELECT DISTINCT date FROM read_parquet('{glob}', hive_partitioning=true) {wo}"
        ).df()
    finally:
        con.close()
    return [] if df.empty else sorted(pd.to_datetime(df["date"]).dt.date)


def read_manifest() -> pd.DataFrame:
    """Die Karte aus dem Lake. Leerer Frame, wenn Schicht 2 nie gebaut wurde.

    Der Frame wird kopiert zurückgegeben: Aufrufer filtern und schreiben
    Spalten, und eine geteilte Referenz würde den nächsten Read vergiften.
    """
    global _manifest_memo
    path = storage.cache_path(MANIFEST_PATH)
    key = _manifest_cache_key(path)
    now = time.monotonic()
    if (
        _manifest_memo is not None
        and _manifest_memo[0] == key
        and now - _manifest_memo[1] < _lake_cache_s(_MANIFEST_TTL_S)
    ):
        return _manifest_memo[2].copy()

    if not storage.exists(path):
        leer = pd.DataFrame(columns=list(_MANIFEST_COLUMNS))
        _manifest_memo = (key, now, leer)
        return leer.copy()
    df = storage.read_parquet(path)
    for col in ("first", "last"):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col]).dt.date
    _manifest_memo = (key, now, df)
    return df.copy()


def identity_map_from_manifest(manifest: pd.DataFrame | None = None) -> IdentityMap:
    """Die geschriebene Karte als ``IdentityMap`` zurücklesen.

    **Warum das reicht.** ``materialise()`` liest aus jeder Zeile genau fünf
    Felder — ``instrument``, ``code``, ``exchange``, ``first``, ``last`` — und
    alle fünf stehen im Manifest. Die Karte dafür neu zu rechnen kostet einen
    Vollscan über sämtliche Kurspartitionen; am 2026-09-01 waren das 32 Minuten
    für 6.109 Tage, und der Aufwand wächst mit dem Lake.

    Gedacht für den Fall „Karte ist aktuell, es fehlen nur Kursdateien" — der
    Normalfall, sobald ein Universum dazukommt. Wer die Karte selbst erneuern
    will, braucht weiter ``segments_from_lake`` + ``build_identity_map``.

    Die Kennzahlen (``lake_first``/``lake_last``) kommen aus den Zeilen selbst,
    damit ein zurückgelesenes Objekt nicht so tut, als wüsste es weniger als
    ein frisch gebautes.
    """
    df = read_manifest() if manifest is None else manifest
    if df.empty:
        return IdentityMap(rows=[])
    rows = df.to_dict("records")
    return IdentityMap(
        rows=rows,
        lake_first=min(r["first"] for r in rows),
        lake_last=max(r["last"] for r in rows),
    )


def instruments_for_codes(
    codes: Iterable[str], *, manifest: pd.DataFrame | None = None
) -> tuple[list[str], list[str]]:
    """Alle Instrument-Schlüssel zu diesen Tickern — **jedes** Segment.

    Nicht ``resolve_symbols``: das löst einen Ticker für *ein* Fenster auf und
    wirft bei einem Besitzerwechsel darin. Für die Materialisierung ist genau
    die Vorsicht falsch — wer die Kursdateien schreibt, weiß noch nicht, über
    welches Fenster später gerechnet wird. Ein Segment mehr kostet eine Datei;
    ein Segment zu wenig kostet einen Backtest, der mit „keine Kursdateien"
    abbricht.

    Returns
    -------
    (instrumente, unbekannt)
        ``unbekannt`` sind Ticker ohne jede Zeile in der Karte — eine Auskunft,
        kein Fehler: ein Universum darf Papiere führen, die der Lake (noch)
        nicht hat.
    """
    df = read_manifest() if manifest is None else manifest
    gesucht = {str(c).strip().upper() for c in codes if str(c).strip()}
    if df.empty or not gesucht:
        return [], sorted(gesucht)

    code_spalte = df["code"].astype(str).str.upper()
    treffer = df[code_spalte.isin(gesucht)]
    gefunden = set(code_spalte[code_spalte.isin(gesucht)])
    return sorted(treffer["instrument"].astype(str)), sorted(gesucht - gefunden)


def mit_kursen_nach(
    instrumente: Iterable[str], stichtag: date, *, manifest: pd.DataFrame | None = None
) -> set[str]:
    """Welche dieser Instrumente führen im Lake noch Kurse **nach** ``stichtag``?

    Die eine Frage, die der Katalog über ein verschwundenes Papier beantworten
    kann — und die einzige, die er hier beantworten muss. Der Backtest sieht
    nur, dass eine Reihe im Rahmen aufhört; ob das Papier endete oder die
    Abdeckung, steht nicht in den Kursen. Hier steht es: reicht das Segment
    über das Fenster hinaus, war das Ende im Rahmen keines.

    ``active`` zählt mit, weil ``last`` allein den Fall am Lake-Rand nicht
    trifft: liegt das Fensterende auf der Front, hat auch ein lebendes Papier
    keine Kurse *danach*.

    **Was hier nicht steht.** Ob eine Streichung eine Insolvenz oder eine
    Übernahme war. EODHDs ``exchange-symbol-list`` führt keinen Grund, und die
    Karte hat nichts, woraus sich einer ableiten ließe (siehe #318). Diese
    Funktion trennt „endete" von „endete nicht" — und wo sie „endete" sagt,
    bleibt die vorsichtige Annahme stehen.
    """
    karte = read_manifest() if manifest is None else manifest
    gesucht = {str(i) for i in instrumente}
    if karte.empty or not gesucht or "instrument" not in karte.columns:
        return set()

    treffer = karte[karte["instrument"].astype(str).isin(gesucht)]
    if treffer.empty:
        return set()

    weiter = pd.Series(False, index=treffer.index)
    if "last" in treffer.columns:
        letzte = pd.to_datetime(treffer["last"], errors="coerce")
        weiter |= (letzte > pd.Timestamp(stichtag)).fillna(False)
    if "active" in treffer.columns:
        weiter |= treffer["active"].fillna(False).astype(bool)
    return set(treffer.loc[weiter, "instrument"].astype(str))


def codes_mit_eindeutiger_identitaet(*, manifest: pd.DataFrame | None = None) -> frozenset[str]:
    """Ticker, hinter denen genau **ein** Papier steht (#314).

    **Wozu.** Der Instrumentenkatalog kennt keine Zeit: er fuehrt einen Eintrag
    je Kuerzel — Boerse, Wertpapierart, Name, ISIN. Schicht 2 weiss dagegen
    laengst, dass ein Kuerzel mehreren Papieren nacheinander gehoeren kann.
    Wo das zutrifft, beschreibt die Katalogauskunft **hoechstens eines** davon,
    und welches, sagt niemand.

    Am 2026-09-02 gemessen: `LDG` traegt drei Segmente — Longs Drug Stores
    (2000–2008, von CVS gekauft), ab 2015 die vietnamesische LDG Investment,
    ab 2021 ein drittes Papier. Der Katalog nennt „Longs Drug Stores Corp",
    also s1. Ein Screen zum 2020-01-02 rechnete mit den Kursen von s2 und
    bekam seine Zulassung von s1 — und `LDG` stand damit auf **Rang 1** eines
    Top-500, vor AAPL und AMZN. Dieselbe Falle wie BBBY (ADR-013), eine Ebene
    hoeher: dort auf Kursebene, hier auf Katalogebene.

    **Warum die Regel so grob ist, wie sie ist.** Naheliegend waere, das zum
    Stichtag aktive Segment zu bestimmen und nur dessen Katalogauskunft zu
    nehmen. Dafuer braeuchte es eine Zuordnung Katalogeintrag → Segment, und
    die gibt es nicht: beobachtet ist nur, dass der Katalog bei `LDG`, `VPI`
    und `ACL` jeweils die *erste* Firma nennt — drei Faelle sind keine Regel.
    Solange das so ist, ist „mehr als ein Segment" gleichbedeutend mit „die
    Auskunft ist nicht belegt".

    **Die Richtung des Fehlers.** Ein zu Unrecht ausgeschlossener Ticker fehlt
    in einem Korb von 500, und sein Platz geht an den naechstliquiden. Ein zu
    Unrecht aufgenommener steht ganz oben und verdraengt einen echten Titel.
    Gemessen kostet die Regel 3,8 % der Ticker in `us_top500_liquid`.
    """
    df = read_manifest() if manifest is None else manifest
    if df.empty:
        return frozenset()
    codes = df["code"].astype(str).str.upper()
    je_code = codes.value_counts()
    return frozenset(je_code[je_code == 1].index)


def letzter_kurstag_je_code(*, manifest: pd.DataFrame | None = None) -> dict[str, date]:
    """Letzter Kurstag je Ticker laut Karte, über alle Segmente (#402).

    Für ``ScreenCriteria.series_last``: welcher Code einer Doppelgruppe zum
    Stichtag der gehandelte war. Nach einer Umbenennung endet der alte Code
    (ANTM 2022), der neue läuft weiter (ELV) — trägt aber in Schicht 1 die
    Historie des alten rückwirkend mit.
    """
    df = read_manifest() if manifest is None else manifest
    if df.empty:
        return {}
    letzte = pd.to_datetime(df["last"]).groupby(df["code"].astype(str).str.upper()).max()
    return {str(c): t.date() for c, t in letzte.items()}


#: Wer gerade materialisiert. Verhindert, dass zwei Laeufe dieselben
#: Instrument-Partitionen schreiben.
MATERIALISE_LOCK_PATH = f"{RESOLVED_PREFIX}/_materialise.lock.json"

#: Ab wann eine Sperre als verwaist gilt — gemessen am **letzten
#: Lebenszeichen**, nicht am Start (#339).
#:
#: Bis 2026-09-13 stand hier „zwei Stunden ab `seit`", begründet mit dem
#: längsten Lauf von 2.192 Sekunden. Ein `--all` über 151.828 Instrumente
#: dauert aber 13 Stunden und mehr. Am 2026-09-09 um 01:12 UTC hielt die
#: Nightly Manos zehn Stunden alte Sperre deshalb für verwaist, obwohl der
#: Lauf schrieb, räumte 5.730 Partitionen und scheiterte dann selbst.
#:
#: Mit Lebenszeichen alle ``MATERIALISE_LOCK_HEARTBEAT_S`` sind 30 Minuten
#: sechs verpasste Pulse — ein toter Lauf blockiert nicht lange, ein
#: lebender nie.
MATERIALISE_LOCK_STALE_S = 1800

#: Wie oft ein laufender Lauf seine Sperre erneuert. DuckDB gibt den GIL
#: während einer Abfrage frei (2026-09-13 gemessen: 133 Pulse in 13 s
#: Abfrage, grösste Lücke 0,1 s) — der Puls läuft also auch mitten im `COPY`.
MATERIALISE_LOCK_HEARTBEAT_S = 300


class MaterialiseLockedError(RuntimeError):
    """Ein anderer Lauf schreibt gerade Kursdateien."""


def _sperre_lesen(pfad: str) -> dict | None:
    """Die Sperre als dict, ``None`` wenn keine da ist, ``{}`` wenn unlesbar."""
    import json

    if not storage.exists(pfad):
        return None
    try:
        halter = json.loads(storage._read_text(pfad))
    except Exception:  # noqa: BLE001 - eine kaputte Sperre ist keine Sperre
        return {}
    return halter if isinstance(halter, dict) else {}


@contextmanager
def materialise_lock(
    *,
    stale_after_s: float = MATERIALISE_LOCK_STALE_S,
    heartbeat_s: float = MATERIALISE_LOCK_HEARTBEAT_S,
):
    """Sperre gegen zwei gleichzeitige Materialisierungslaeufe.

    **Warum es sie gibt.** `materialise` raeumt die Zielpartitionen vor dem
    Schreiben (`delete_trees`) — das ist der Schutz gegen die doppelten
    Zeitstempel aus #311. Er greift innerhalb *eines* Laufs. Laufen zwei
    gleichzeitig, raeumt der zweite, waehrend der erste schreibt, und beide
    legen ihre Dateien nebeneinander.

    Am 2026-09-03 genau so passiert: zwei Messlaeufe ueberlappten sich auf dem
    produktiven Lake, und `code.AGCO.US.s1` trug danach 11.220 Zeilen statt
    5.845. Derselbe Schaden wie #311, andere Ursache — dort verschiedene
    DuckDB-Parallelitaet innerhalb eines Laufs, hier zwei Laeufe.

    **Was die Sperre nicht ist.** Kein verteiltes Lock. Objektspeicher kennt
    kein atomares „anlegen, falls nicht vorhanden", und zwei Laeufe, die in
    derselben Sekunde starten, koennen beide durchkommen. Sie faengt den Fall,
    der real vorkommt — ein zweiter Lauf, waehrend der erste noch arbeitet —
    und sagt dann, **wer** sperrt und seit wann. Das ist der Unterschied
    zwischen einem stillen Datenschaden und einer Fehlermeldung.

    **Zwei Regeln seit #339**, beide aus der Nacht auf den 2026-09-09:

    * **Verwaist ist, wer schweigt, nicht wer lange läuft.** Ein Puls erneuert
      ``lebt`` alle ``heartbeat_s``; gealtert wird ab dort. Eine Sperre ohne
      ``lebt`` (ältere Fassung) altert weiter ab ``seit``.
    * **Weg ist nicht übernommen.** Die Nightly hatte Manos Sperre
      überschrieben und die Datei am Ende gelöscht — ab da lief sein Lauf ohne
      jede Sperre weiter. Findet der Puls die Sperre nicht mehr, setzt er sie
      neu. Trägt sie ein fremdes ``token``, kämpft er nicht darum, sondern
      meldet es; und aufgeräumt wird nur die eigene.
    """
    import json
    import os
    import socket
    import threading
    import uuid
    from datetime import datetime, timezone

    pfad = storage.cache_path(MATERIALISE_LOCK_PATH)
    halter = _sperre_lesen(pfad)
    if halter is not None:
        try:
            bezug = datetime.fromisoformat(halter.get("lebt") or halter["seit"])
            alter = (datetime.now(timezone.utc) - bezug).total_seconds()
        except Exception:  # noqa: BLE001 - eine kaputte Sperre ist keine Sperre
            alter = stale_after_s + 1
        if alter <= stale_after_s:
            raise MaterialiseLockedError(
                f"Ein anderer Lauf materialisiert seit {halter.get('seit', '?')} "
                f"({halter.get('host', '?')}, PID {halter.get('pid', '?')}, "
                f"letztes Lebenszeichen vor {alter:.0f} s). "
                f"Zwei gleichzeitige Laeufe erzeugen doppelte Zeitstempel — siehe "
                f"#311. Warten, oder die Sperre loeschen, wenn der Lauf tot ist: "
                f"{MATERIALISE_LOCK_PATH}"
            )
        log.warning(
            "Verwaiste Materialisierungs-Sperre (%s, PID %s, %.0f s ohne Lebenszeichen) "
            "wird uebergangen.",
            halter.get("host", "?"),
            halter.get("pid", "?"),
            alter,
        )

    jetzt = datetime.now(timezone.utc)
    eigene = {
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "seit": jetzt.isoformat(timespec="seconds"),
        "lebt": jetzt.isoformat(),
        "token": uuid.uuid4().hex,
    }
    storage._write_text(pfad, json.dumps(eigene))

    stopp = threading.Event()
    # Hält den Puls an, solange er schreibt — sonst könnte er die Sperre nach
    # dem Aufräumen neu anlegen.
    schreibt = threading.Lock()

    def _puls() -> None:
        while not stopp.wait(heartbeat_s):
            with schreibt:
                if stopp.is_set():
                    return
                try:
                    aktuell = _sperre_lesen(pfad)
                    if aktuell is None:
                        log.warning(
                            "Materialisierungs-Sperre war verschwunden, obwohl dieser Lauf "
                            "noch schreibt — neu gesetzt."
                        )
                    elif aktuell.get("token") != eigene["token"]:
                        # Übernommen — nicht zurückerobern. Wer die Sperre
                        # übergangen hat, schreibt jetzt; ein Kampf um die
                        # Datei machte es nur schlimmer.
                        log.error(
                            "Materialisierungs-Sperre gehoert nicht mehr diesem Lauf "
                            "(jetzt: %s, PID %s) — ein zweiter Lauf schreibt vermutlich mit.",
                            (aktuell or {}).get("host", "?"),
                            (aktuell or {}).get("pid", "?"),
                        )
                        return
                    eigene["lebt"] = datetime.now(timezone.utc).isoformat()
                    storage._write_text(pfad, json.dumps(eigene))
                except Exception as exc:  # noqa: BLE001 - ein Aussetzer ist kein Abbruch
                    log.warning("Lebenszeichen der Sperre nicht geschrieben: %s", exc)

    puls = threading.Thread(target=_puls, name="materialise-lock-puls", daemon=True)
    puls.start()
    try:
        yield
    finally:
        with schreibt:
            stopp.set()
        puls.join(timeout=60)
        # **Auch nach einem Fehler.** Eine Sperre, die einen Absturz
        # ueberlebt, blockiert die naechste Nacht — und der Betreiber sieht nur
        # eine Kette, die nichts tut. **Aber nur die eigene.**
        try:
            aktuell = _sperre_lesen(pfad)
            if aktuell is not None and aktuell.get("token") == eigene["token"]:
                storage.delete_tree(pfad)
            elif aktuell is not None:
                log.warning(
                    "Materialisierungs-Sperre gehoert inzwischen %s (PID %s) — bleibt stehen.",
                    aktuell.get("host", "?"),
                    aktuell.get("pid", "?"),
                )
        except Exception:  # noqa: BLE001 - der Lauf ist wichtiger als sein Aufraeumen
            log.warning("Materialisierungs-Sperre liess sich nicht loeschen: %s", pfad)


def materialise(imap: IdentityMap, *, only: list[str] | None = None) -> int:
    """Schreibt je Instrument eine Parquet-Datei aus Schicht 1.

    ``only`` beschränkt auf bestimmte Instrument-Schlüssel — der Weg, mit dem
    man ein Universum materialisiert, ohne 26.000 Dateien anzufassen.

    **Ein Durchlauf, nicht einer pro Instrument.** Die naheliegende Fassung
    filtert Schicht 1 je Instrument einmal; bei 26.000 Instrumenten über 7.700
    Tagespartitionen wären das 26.000 volle Scans. Stattdessen wird die Karte
    als Tabelle in DuckDB registriert, einmal gegen die Kurse gejoint und
    partitioniert geschrieben. Der Join über ``date BETWEEN first AND last``
    ist dabei die Stelle, an der die Segmentierung wirkt: eine Zeile von 2007
    kann nicht im Instrument des Nachfolgers landen, weil sie außerhalb seines
    Fensters liegt.

    Gibt die Zahl geschriebener Instrumente zurück. Bestehende Dateien werden
    überschrieben: die Schicht ist abgeleitet, ein Rebuild ist ihr Normalfall.
    """
    rows = imap.rows
    if only:
        gewuenscht = set(only)
        rows = [r for r in rows if r["instrument"] in gewuenscht]
    if not rows:
        return 0

    karte = pd.DataFrame(
        [
            {
                "instrument": r["instrument"],
                "code": r["code"],
                "exchange": r["exchange"],
                "first": r["first"],
                "last": r["last"],
            }
            for r in rows
        ]
    )

    glob = _prices_glob()
    ziel = storage.cache_path(RESOLVED_PREFIX)

    # **Erst räumen, dann schreiben.** DuckDBs ``OVERWRITE_OR_IGNORE`` lässt
    # Dateien stehen, die dieser Lauf nicht selbst schreibt: legte ein früherer
    # Lauf zwei Dateien in eine Partition und dieser nur eine, bleibt die
    # zweite liegen. Am 2026-09-01 trug ``code.BP.US.s1`` deshalb
    # ``data_0.parquet`` (6.109 Zeilen, 1996–2020) **und** ``data_1.parquet``
    # (3.818 Zeilen, 2005–2020) nebeneinander — genau 3.818 doppelte
    # Zeitstempel, und daran ist der Load des ersten rekonstituierten
    # Universums gescheitert. Dieselbe Ursache erklärt die ``high < low``-Bars:
    # High aus der einen Datei, Low aus der anderen.
    #
    # ``OVERWRITE`` wäre der naheliegende Schalter und ist die falsche Wahl:
    # gemessen räumt es den **ganzen** Zielbaum, nicht nur die geschriebenen
    # Partitionen. Mit ``only=[…]`` würde aus dem Bugfix ein Datenverlust.
    #
    # **Und beides gehört unter dieselbe Sperre.** Das Räumen schützt gegen
    # zwei Dateien aus *einem* Lauf; gegen zwei gleichzeitige Läufe schützt es
    # nicht — dort räumt der zweite, während der erste schreibt. Am 2026-09-03
    # genau so passiert (`materialise_lock`).
    #
    # Der Filter steht als eigene WHERE-Klausel, nicht im Join: DuckDB
    # überspringt Partitionen nur nach einem Prädikat auf der Partitionsspalte.
    # Aus `date BETWEEN m.first AND m.last` (Join) folgt kein Pruning — es
    # liest jede Partition und verwirft danach.
    ab = _ab_klausel("p.date")

    with materialise_lock():
        return _materialise_unlocked(rows, karte, glob, ziel, ab)


def _materialise_unlocked(rows, karte, glob, ziel, ab) -> int:
    """Räumen und Schreiben — nur aus `materialise` heraus aufrufen.

    Getrennt, damit die Sperre **beides** umschliesst. Ein Lauf, der nur den
    COPY sperrt, hat dasselbe Problem eine Zeile weiter oben.
    """
    storage.delete_trees(
        storage.cache_path(RESOLVED_PREFIX),
        [f"instrument={r['instrument']}" for r in rows],
    )

    con = storage._duckdb_conn()
    try:
        con.register("identitaet", karte)
        _kopieren(con, glob, ziel, ab, rows)
    finally:
        con.close()
        # Auch nach einem Abbruch: geräumt ist geräumt. Der Stempel geht in
        # den Fingerabdruck der Universums-Bündel ein — ein Bündel vom alten
        # Stand passt danach nicht mehr (`quantrace/buendel.py`).
        _stempeln()

    # Was wirklich entstanden ist, sagt der Lake — nicht die Absicht. Bei
    # einem Instrument ohne passende Kurszeile schreibt DuckDB keine Partition.
    _drop_materialised_cache()
    return len(materialised_keys() & {r["instrument"] for r in rows})


def _stempeln() -> None:
    try:
        from quantrace import buendel

        buendel.schreibe_stempel()
    except Exception as exc:  # noqa: BLE001 - der Stempel darf das Schreiben nicht kippen
        log.warning(
            "Stempel für die Universums-Bündel nicht geschrieben (%s) — "
            "vorhandene Bündel vor dem nächsten Lauf löschen: bundles/",
            exc,
        )


class MaterialiseUnvollstaendigError(RuntimeError):
    """Das ``COPY`` ist gescheitert, nachdem die Zielpartitionen geräumt waren.

    **Der Rückweg aus #339, Punkt 3.** Räumen vor dem Schreiben ist richtig
    (#311, ``code.BP.US.s1``), aber stirbt das ``COPY`` danach, bleiben Löcher —
    am 2026-09-09 so bei 5.730 Instrumenten, ausgelöst von einem R2-Timeout.
    Die Löcher selbst lassen sich hier nicht vermeiden, ohne jede Datei doppelt
    zu schreiben (Staging plus Server-Kopie, ~146.000 Kopien für ``--all``).
    Was sich vermeiden lässt, ist, dass niemand es merkt: die Meldung nennt die
    Zahl und den Befehl, der genau diese Instrumente zurückholt.
    """

    def __init__(self, fehlen: list[str] | None, gesamt: int, ursache: BaseException) -> None:
        self.fehlen = fehlen
        self.ursache = ursache

        def _zahl(n: int) -> str:
            return f"{n:,}".replace(",", ".")

        wie_viele = "unbekannt viele" if fehlen is None else _zahl(len(fehlen))
        super().__init__(
            f"Das COPY ist abgebrochen ({type(ursache).__name__}: {ursache}). "
            f"{wie_viele} von {_zahl(gesamt)} Instrumenten sind geräumt, aber nicht "
            "neu geschrieben. Rückweg: scripts/build_resolved.py --from-manifest "
            "--fehlende — schreibt genau die Instrumente der Karte, denen die "
            "Kursdatei fehlt."
        )


def _kopieren(con, glob: str, ziel: str, ab: str, rows) -> None:
    """Das ``COPY`` — und wenn es scheitert, die Bilanz der Löcher."""
    try:
        con.execute(
            f"""
            COPY (
                SELECT
                    m.instrument AS instrument,
                    p.code AS code,
                    COALESCE(NULLIF(TRIM(p.exchange_short_name), ''), 'US') AS exchange,
                    p.date AS date,
                    p.open, p.high, p.low, p.close, p.volume, p.adjusted_close
                FROM read_parquet('{glob}', hive_partitioning=true) p
                JOIN identitaet m
                  ON p.code = m.code
                 AND COALESCE(NULLIF(TRIM(p.exchange_short_name), ''), 'US') = m.exchange
                 AND p.date >= m.first AND p.date <= m.last
                WHERE TRUE{ab}
                ORDER BY m.instrument, p.date
            ) TO '{ziel}'
            (FORMAT PARQUET, PARTITION_BY (instrument), OVERWRITE_OR_IGNORE)
            """
        )
    except Exception as exc:
        _drop_materialised_cache()
        try:
            da = materialised_keys()
            fehlen: list[str] | None = [
                str(r["instrument"]) for r in rows if r["instrument"] not in da
            ]
        except Exception:  # noqa: BLE001 - die Bilanz darf die Ursache nicht verdecken
            fehlen = None
        log.error(
            "materialise: COPY gescheitert, %s Instrumente ohne Kursdatei",
            "?" if fehlen is None else len(fehlen),
        )
        raise MaterialiseUnvollstaendigError(fehlen, len(rows), exc) from exc


@dataclass(frozen=True)
class MembershipResolution:
    """Wie die Ticker eines rekonstituierten Universums auf Papiere zeigen.

    ``perioden_symbole`` ist die umgeschriebene Mitgliedschaft: je Periode die
    **Anzeigenamen** statt der rohen Ticker. Nur dort weicht es ab, wo ein
    Ticker über die Perioden hinweg auf verschiedene Papiere zeigt.
    """

    #: Anzeigename → Instrument-Schlüssel. Der Anzeigename ist der Ticker,
    #: solange er eindeutig ist.
    zuordnung: dict[str, str]
    #: Ticker → seine Anzeigenamen, **nur** bei Spaltung. Der Beleg dafür, dass
    #: eine Spalte nicht die ganze Geschichte des Kürzels ist.
    epochen: dict[str, list[str]]
    #: Je Periode die Anzeigenamen — die Mitgliedschaft, umgeschrieben.
    perioden_symbole: list[list[str]]
    #: Ticker ohne jede Zeile im Fenster ihrer Mitgliedschaft.
    fehlend: list[str]
    #: Ticker, die **innerhalb einer Periode** mehrdeutig blieben. Sie fehlen
    #: in dieser Periode, statt den ganzen Lauf abzubrechen.
    mehrdeutig: dict[str, list[date]]


def _epochen_name(code: str, n: int) -> str:
    """``ACL`` → ``ACL__S1``/``ACL__S2``, sobald das Kürzel gespalten wird.

    **Beide** Epochen bekommen ein Suffix, nicht nur die zweite. Bliebe die
    erste ``ACL``, sähe sie aus wie „die" Reihe des Kürzels — und genau das ist
    sie dann nicht mehr. Nur Grossbuchstaben, Ziffern und Unterstrich, damit
    der Name überall durchgeht, wo ein Ticker durchgeht.
    """
    return f"{code}__S{n}"


class EmptyManifestError(RuntimeError):
    """Die Instrumentenkarte ist leer — das ist keine Aussage über das Universum.

    Ohne Karte löst kein Kürzel auf, jede Mitgliedschaftsperiode wird leer, und
    ``Membership`` meldet „Periode ab … enthält kein Symbol — eher ist die
    Regel zu eng oder der Lake zu dünn". Das schickt in die Daten, obwohl die
    Ursache in der Konfiguration liegt.

    Eigener Typ und keine ``ValueError``: Aufrufer, die ein zu enges Universum
    abfangen wollen, sollen diesen Fall **nicht** mitfangen.
    """


def resolve_membership(
    perioden: Sequence[tuple[date, date, Sequence[str]]],
    *,
    manifest: pd.DataFrame | None = None,
    min_segment_bars: int = DEFAULT_MIN_SEGMENT_BARS,
) -> MembershipResolution:
    """Ticker → Papiere, **je Mitgliedschaftsperiode** statt über alles.

    **Warum das nötig ist.** ``resolve_symbols`` löst über *ein* Fenster auf
    und bricht ab, sobald ein Kürzel darin den Besitzer gewechselt hat. Für ein
    survivorship-freies Universum über zwanzig Jahre ist das keine Ausnahme:
    am 2026-09-01 trugen 75 der 1.934 Ticker in ``us_top500_liquid`` mehr als
    ein Segment, und ein einziger davon (``ACL`` — Alcon bis 2011, danach ein
    fremdes Papier) brach den gesamten Load ab.

    Das Universum weiss aber, **wann** ein Ticker Mitglied war. Innerhalb einer
    Halbjahresperiode ist ``ACL`` eindeutig. Aufgelöst wird deshalb je Periode.

    **Gespalten wird im Zweifel.** Zeigt ein Ticker über die Perioden hinweg
    auf verschiedene Papiere, werden daraus getrennte Spalten. Die Alternative
    — verketten — erzeugte am Übergang eine Rendite zwischen zwei fremden
    Firmen, und die sieht hinterher niemand mehr. Der Preis der Vorsicht ist
    eine unnötig geteilte Position, falls es doch dieselbe Firma war (eine
    Segmentgrenze kann auch aus einer Lücke im Lake stammen); dieser Fehler
    ist sichtbar, der andere nicht.

    Von 1.934 Tickern traf das am 2026-09-01 sechs.
    """
    man = read_manifest() if manifest is None else manifest

    # **Eine leere Karte ist kein leeres Universum.** Ohne diesen Guard
    # löst nichts auf, jede Periode wird leer, und `Membership` meldet
    # „Periode ab 2000-01-03 enthält kein Symbol — eher ist die Regel zu eng
    # oder der Lake zu dünn". Beides stimmt dann nicht: es fehlt die Karte.
    #
    # Am 2026-09-07 hat genau das eine Viertelstunde gekostet: die CLI lud
    # `.env` nicht (anders als jedes Skript unter `scripts/`), also war kein
    # R2-Zugang gesetzt, `read_manifest()` gab einen leeren Frame zurück — und
    # die Meldung schickte in die Daten statt in die Konfiguration. Die CLI
    # lädt `.env` seitdem; ein Netzaussetzer sieht hier aber weiterhin genauso
    # aus wie eine fehlende Karte, und deshalb bleibt der Guard.
    #
    # Derselbe Fehlertyp wie überall sonst in diesem Projekt: **unbekannt als
    # leer gemeldet.** `DataCoverage` unterscheidet es (#307), das
    # Befund-Register unterscheidet es (#327), hier fehlte es.
    if man.empty:
        raise EmptyManifestError(
            "Die Instrumentenkarte (Schicht 2) ist leer — das ist etwas "
            "anderes als ein leeres Universum. Entweder wurde sie nie gebaut "
            "(`python scripts/build_resolved.py`), oder der Lake ist nicht "
            f"erreichbar: QUANTRACE_DATA_LAKE={storage.lake_description()[0]}. "
            "Prüf die Zugangsdaten (`.env`: R2_ENDPOINT_URL, AWS_ACCESS_KEY_ID, "
            "AWS_SECRET_ACCESS_KEY) — ein Netzaussetzer sieht hier genauso aus "
            "wie eine fehlende Karte."
        )

    # **Einmal auf die Kürzel des Universums eindampfen.** `resolve_symbols`
    # filtert je Aufruf das ganze Manifest; bei 42 Stichtagen gegen 87.249
    # Zeilen waren das am 2026-09-01 fünf Minuten. Die Union der Mitglieder
    # sind rund 2.000 Zeilen — dieselbe Antwort, ein Vierzigstel der Arbeit.
    if not man.empty:
        alle_codes = {
            str(s).strip().upper() for _, _, symbole in perioden for s in symbole if str(s).strip()
        }
        man = man[man["code"].astype(str).str.upper().isin(alle_codes)]

    zuordnung: dict[str, str] = {}
    perioden_symbole: list[dict[str, str]] = []
    je_code: dict[str, list[str]] = {}
    fehlend: set[str] = set()
    mehrdeutig: dict[str, list[date]] = {}

    for von, bis, symbole in perioden:
        codes = [str(s).strip().upper() for s in symbole if str(s).strip()]
        try:
            aufgeloest, fehlt = resolve_symbols(
                codes, von, bis, manifest=man, min_segment_bars=min_segment_bars
            )
        except AmbiguousCodeError as exc:
            # **Nur das schuldige Kürzel entfernen, dann den Stapel wiederholen.**
            # Ein mehrdeutiges Symbol darf nicht den ganzen Stichtag kippen —
            # die anderen 499 sind in Ordnung. Alle einzeln aufzulösen wäre der
            # naheliegende Weg und kostete am 2026-09-01 das Fünffache der
            # Laufzeit; der Fehler nennt den Schuldigen, also reicht ein
            # Durchlauf je Fund.
            rest = list(codes)
            aufgeloest, fehlt = {}, []
            while True:
                schuldig = exc.code or ""
                if not schuldig or schuldig not in rest:  # pragma: no cover - Notausgang
                    mehrdeutig.setdefault(schuldig or "?", []).append(von)
                    break
                mehrdeutig.setdefault(schuldig, []).append(von)
                rest.remove(schuldig)
                try:
                    aufgeloest, fehlt = resolve_symbols(
                        rest, von, bis, manifest=man, min_segment_bars=min_segment_bars
                    )
                    break
                except AmbiguousCodeError as weiterer:
                    exc = weiterer
        fehlend.update(fehlt)

        for code, instrument in aufgeloest.items():
            liste = je_code.setdefault(code, [])
            if instrument not in liste:
                liste.append(instrument)
        # **Die Zuordnung dieser Periode behalten.** Sie ein zweites Mal zu
        # rechnen, um die Mitgliedschaft umzuschreiben, kostete am 2026-09-01
        # 21.000 zusätzliche Manifest-Scans und elf Minuten für ein Universum,
        # dessen erste Runde Sekunden braucht.
        perioden_symbole.append(dict(aufgeloest))

    # Anzeigenamen vergeben — Suffix nur, wo ein Kürzel wirklich gespalten ist.
    epochen: dict[str, list[str]] = {}
    instrument_name: dict[str, str] = {}
    for code, instrumente in je_code.items():
        if len(instrumente) == 1:
            zuordnung[code] = instrumente[0]
            instrument_name[instrumente[0]] = code
            continue
        namen = []
        for i, instrument in enumerate(instrumente, start=1):
            name = _epochen_name(code, i)
            zuordnung[name] = instrument
            instrument_name[instrument] = name
            namen.append(name)
        epochen[code] = namen

    # Die Mitgliedschaft auf die Anzeigenamen umschreiben — aus der Zuordnung,
    # die oben schon feststand.
    umgeschrieben = [
        sorted(instrument_name[instrument] for instrument in zuordnung_der_periode.values())
        for zuordnung_der_periode in perioden_symbole
    ]

    return MembershipResolution(
        zuordnung=zuordnung,
        epochen=epochen,
        perioden_symbole=umgeschrieben,
        # **Fehlend ist, wer in keiner Periode aufgelöst wurde.** Fehlt ein
        # Kürzel nur in einer späteren Periode, ist das das Ende des Papiers,
        # nicht eine Datenlücke: der Screen wählt zum Stichtag auch Papiere,
        # deren letzter Handelstag ein paar Sessions davor lag. Am 2026-12-21
        # an `us_top500_liquid_v2` gemessen: 39 der 52 „fehlenden" Kürzel
        # (YHOO, TWX, ESRX …) waren geladen und gerechnet und standen trotzdem
        # unter „ohne Daten".
        fehlend=sorted(fehlend - set(je_code)),
        mehrdeutig=mehrdeutig,
    )


class AmbiguousCodeError(ValueError):
    """Ein Code gehörte im angefragten Fenster mehr als einem Papier.

    Das ist der BBBY-Fall in seiner teuersten Form: die Anfrage überspannt den
    Besitzerwechsel. Es gibt keine richtige Antwort — eines der beiden Papiere
    zu wählen erfindet Historie, beide zu verketten auch.

    ``code`` nennt das schuldige Kürzel **maschinenlesbar**. Ohne das bleibt
    einem Aufrufer, der weitermachen will, nur die Meldung zu parsen oder alle
    Symbole einzeln nachzufassen — Letzteres kostete `resolve_membership` am
    2026-09-01 fünf Minuten für ein Universum, dessen Auflösung Sekunden
    braucht.
    """

    def __init__(self, message: str, *, code: str = "") -> None:
        super().__init__(message)
        self.code = code


def resolve_symbols(
    codes: list[str],
    start: date,
    end: date,
    *,
    manifest: pd.DataFrame | None = None,
    min_segment_bars: int = DEFAULT_MIN_SEGMENT_BARS,
) -> tuple[dict[str, str], list[str]]:
    """Ticker → Instrument-Schlüssel **für ein Zeitfenster**.

    Returns
    -------
    (aufgeloest, fehlend)
        ``aufgeloest`` bildet den angefragten Code auf den Instrument-Schlüssel
        ab, dessen Segment das Fenster überlappt. ``fehlend`` sind Codes, für
        die im Fenster nichts liegt.

    Raises
    ------
    AmbiguousCodeError
        Wenn **zwei** Segmente desselben Codes das Fenster überlappen. Dann hat
        der Ticker während der Anfrage den Besitzer gewechselt, und jede
        automatische Wahl wäre eine Erfindung. Der Aufrufer muss das Fenster
        teilen oder den Instrument-Schlüssel direkt nennen.

        **Nicht** aber, wenn die anderen beendete Stummel unter
        ``min_segment_bars`` sind: ein einzelner Querschnitt aus einem toten
        Code ist kein Besitzerwechsel, und ein Abbruch dafür kostet einen
        Backtest, den nichts gefährdet. Ein kurzes Segment, das bis an die
        Front reicht, löst den Abbruch weiterhin aus — dort sieht eine echte
        Neunotierung genauso aus. Die Tage des kurzen Segments fehlen dann im Ergebnis
        — sie können nicht in die fremde Reihe geraten, weil ``materialise``
        je Instrument auf ``date BETWEEN first AND last`` joint.

    **Warum das Fenster mitentscheidet.** Ohne Zeitbezug wäre `BBBY` heute
    Overstock — und ein Backtest über 2019 bekäme die Kurse einer Firma, die
    den Namen erst 2023 kaufte. Die Segmentierung aus `build_identity_map`
    trennt die beiden; erst dieser Aufruf macht die Trennung nutzbar.
    """
    karte = read_manifest() if manifest is None else manifest
    gesucht = [c.strip().upper() for c in codes if c.strip()]
    if karte.empty:
        return {}, gesucht

    aufgeloest: dict[str, str] = {}
    fehlend: list[str] = []
    for code in gesucht:
        kandidaten = karte[karte["code"].astype(str).str.upper() == code]
        # Überlappung im halboffenen Sinn: das Segment muss im Fenster
        # tatsächlich Bars haben, Berührung an genau einem Tag reicht.
        passend = kandidaten[(kandidaten["first"] <= end) & (kandidaten["last"] >= start)]
        if passend.empty:
            fehlend.append(code)
            continue
        if len(passend) > 1:
            # Erst die beendeten Stummel aussortieren — sonst blockiert ein
            # einzelner Zombie-Bar eine Historie, die niemand bestreitet. Was
            # bis an die Front reicht, bleibt stehen: dort ist eine echte
            # Neunotierung nicht zu unterscheiden. Bleibt danach mehr als eines
            # übrig, ist es ein Besitzerwechsel und der Abbruch bleibt.
            lang = pd.to_numeric(passend["n_bars"], errors="coerce").fillna(0) >= min_segment_bars
            aktiv = (
                passend["active"].fillna(True).astype(bool) if "active" in passend.columns else True
            )
            substanziell = passend[lang | aktiv]
            if len(substanziell) == 1:
                passend = substanziell
        if len(passend) > 1:
            teile = ", ".join(
                f"{r.instrument} ({r.first}…{r.last})" for r in passend.itertuples(index=False)
            )
            raise AmbiguousCodeError(
                f"{code} gehörte zwischen {start} und {end} mehr als einem Papier: {teile}. "
                "Fenster teilen oder den Instrument-Schlüssel direkt angeben — "
                "eine automatische Wahl würde Historie erfinden.",
                code=code,
            )
        aufgeloest[code] = str(passend.iloc[0]["instrument"])
    return aufgeloest, fehlend


#: Ein LIST über `resolved/` bei 42.000+ materialisierten Instrumenten paginiert
#: auf S3/R2 (~1000 Keys je Seite) — gemessen ~11.6s für einen einzelnen Read.
#: `read_instruments` ruft das bei **jedem** Candle-Request auf, bevor es
#: überhaupt ein Fenster kennt: ein Chart über eine Woche zahlte dieselbe
#: Steuer wie „Max". Ändert sich nur bei `materialise`/`prune_stale`
#: (Operator-Lauf, beide löschen den Cache selbst) — fünf Minuten wie die
#: Universe-Coverage (`api.services.market._COVERAGE_TTL_SECONDS`), nicht nur
#: sechzig wie beim Manifest: die Liste ist teurer zu erneuern und ändert sich
#: seltener als die Karte.
_MATERIALISED_TTL_S = 300.0
_materialised_memo: tuple[str, float, frozenset[str]] | None = None


def _drop_materialised_cache() -> None:
    global _materialised_memo
    _materialised_memo = None


def materialised_keys() -> set[str]:
    """Die Instrument-Schlüssel, für die Kursdateien liegen.

    Ein LIST-Aufruf statt eines ``exists`` pro Instrument — bei 26.000
    Instrumenten ist der Unterschied zwischen einem Roundtrip und 26.000.
    """
    global _materialised_memo
    key = _manifest_cache_key(storage.cache_path(RESOLVED_PREFIX))
    now = time.monotonic()
    if (
        _materialised_memo is not None
        and _materialised_memo[0] == key
        and now - _materialised_memo[1] < _lake_cache_s(_MATERIALISED_TTL_S)
    ):
        return set(_materialised_memo[2])

    keys = frozenset(
        name.removeprefix("instrument=")
        for name in storage.list_children(RESOLVED_PREFIX)
        if name.startswith("instrument=")
    )
    _materialised_memo = (key, now, keys)
    return set(keys)


class PruneRefusedError(RuntimeError):
    """Aufräumen abgelehnt — die Karte beschreibt den Lake nicht vollständig.

    Löschen ist die einzige Operation dieser Schicht, die sich nicht durch
    einen Rebuild rückgängig machen lässt (die Rohdaten schon, die abgeleiteten
    Dateien kosten einen Neubau). Deshalb wird hier lieber nichts getan als das
    Falsche.
    """


def stale_keys(karte: IdentityMap | pd.DataFrame) -> set[str]:
    """Materialisierte Instrumente, die in dieser Karte **nicht mehr** vorkommen.

    Nimmt die frisch gebaute ``IdentityMap`` oder das geschriebene Manifest —
    dieselbe Frage, zwei Zeitpunkte: vor dem Schreiben (was würde verwaisen)
    und danach (was ist verwaist).

    Warum es die überhaupt gibt: ``materialise`` schreibt mit
    ``OVERWRITE_OR_IGNORE`` — es überschreibt, was es schreibt, und rührt den
    Rest nicht an. Ändert sich ein Schlüssel, bleibt die alte Partition liegen.

    Und Schlüssel **ändern sich**, solange der Lake wächst: der synthetische
    Schlüssel trägt den Segment-Index (``code.BBBY.US.s1``), und Segmentgrenzen
    werden in Lake-Handelstagen gemessen. Zwei Blöcke, zwischen denen noch
    nichts geladen ist, sehen wie ein Segment aus; füllt der Ladelauf die Jahre
    dazwischen, zerfällt es in ``s1`` und ``s2``. Dasselbe beim Wechsel
    ``synthetic → isin``, sobald die Instrument-Karte den Code kennt.

    Ohne Aufräumen wächst der Rest still mit, und ``materialised_keys`` — die
    Zahl, die „backtestbar" behauptet — zählt ihn mit.
    """
    if isinstance(karte, pd.DataFrame):
        gueltig = set() if karte.empty else set(karte["instrument"].astype(str))
    else:
        gueltig = {r["instrument"] for r in karte.rows}
    return materialised_keys() - gueltig


def prune_stale(imap: IdentityMap, *, partial: bool = False, dry_run: bool = False) -> list[str]:
    """Entfernt die Partitionen aus ``stale_keys``. Gibt die Schlüssel zurück.

    ``partial=True`` sagt: diese Karte wurde nur über einen **Ausschnitt** des
    Lakes gebaut (``--limit-days``). Dann heißt „steht nicht in der Karte"
    nicht „ist veraltet", sondern „lag außerhalb des Ausschnitts" — und
    Löschen würde genau die Instrumente treffen, die in Ordnung sind. Der Fall
    wird abgelehnt statt geraten.

    Eine leere Karte wird aus demselben Grund abgelehnt: sie unterscheidet
    „nichts ist mehr gültig" nicht von „der Bau ist schiefgegangen", und die
    zweite Lesart ist die wahrscheinlichere.

    ``dry_run`` beantwortet dieselbe Frage ohne zu löschen.
    """
    if partial:
        raise PruneRefusedError(
            "Karte aus einem Lake-Ausschnitt (--limit-days) beschreibt nicht den "
            "ganzen Bestand — was hier fehlt, ist nicht veraltet, sondern ungefragt."
        )
    if not imap.rows:
        raise PruneRefusedError(
            "Leere Karte — das ist kein Befund, sondern ein fehlgeschlagener Bau."
        )

    veraltet = sorted(stale_keys(imap))
    if dry_run:
        return veraltet

    for key in veraltet:
        storage.delete_tree(storage.cache_path(f"{RESOLVED_PREFIX}/instrument={key}"))
    if veraltet:
        _drop_materialised_cache()
        # Gelöschte Kursdateien ändern, was ein Universum lädt — das fertige
        # Ergebnis im Bündel ist danach veraltet.
        _stempeln()
        log.info(
            "Schicht 2 aufgeräumt: %d verwaiste Instrument-Partitionen entfernt.", len(veraltet)
        )
    return veraltet


@dataclass(frozen=True)
class Bruch:
    """Ein Instrument, dessen Kursdatei nicht hält, was das Manifest verspricht."""

    instrument: str
    #: ``n_bars`` aus dem Manifest — die Zusage.
    versprochen: int
    #: Zeilen in der materialisierten Kursdatei — was tatsächlich gelesen wird.
    vorhanden: int
    #: ``last`` aus dem Manifest.
    verspricht_bis: date
    #: Letzter Bar in der Datei. ``None``, wenn die Partition leer ist.
    reicht_bis: date | None

    @property
    def fehlend(self) -> int:
        """Positiv: die Datei hinkt nach. Negativ: das Manifest ist das ältere."""
        return self.versprochen - self.vorhanden


@dataclass(frozen=True)
class Materialisierungsbefund:
    """Wie viele Instrumente geprüft wurden, und welche davon auseinanderlaufen."""

    geprueft: int
    brueche: list[Bruch]

    @property
    def ok(self) -> bool:
        return not self.brueche


def stichprobe(karte: pd.DataFrame, *, n: int) -> list[str]:
    """Welche materialisierten Instrumente werden geprüft — deterministisch.

    Zwei Hälften, weil es zwei Fehlerbilder gibt:

    * **Die Hälfte mit den meisten Bars.** Der Rückstand aus #298 ist
      systematisch — Schicht 2 stammt aus einer Zeit, in der der Lake früher
      endete. Er trifft zuerst die Reihen, die am weitesten reichen, und dort
      ist er am größten. AAPL und SPY liegen in dieser Hälfte.
    * **Ein gleichmäßiger Querschnitt über den Rest.** Ein einzelner
      fehlgeschlagener Schreibvorgang ist nicht nach Bar-Zahl sortiert; eine
      reine Top-Liste würde ihn nie sehen.

    Deterministisch und nicht zufällig, damit zwei Läufe dieselbe Antwort
    vergleichbar machen: eine Zahl, die zwischen zwei Aufrufen springt, weil
    die Stichprobe wanderte, ist keine Auskunft über den Lake.
    """
    if karte.empty or n <= 0:
        return []
    vorhanden = materialised_keys()
    kandidaten = karte[karte["instrument"].astype(str).isin(vorhanden)]
    if kandidaten.empty:
        return []

    gereiht = (
        kandidaten.sort_values(["n_bars", "instrument"], ascending=[False, True])["instrument"]
        .astype(str)
        .tolist()
    )
    if len(gereiht) <= n:
        return gereiht

    kopf = gereiht[: n // 2]
    rest = sorted(set(gereiht) - set(kopf))
    schritt = max(1, len(rest) // max(1, n - len(kopf)))
    quer = rest[::schritt][: n - len(kopf)]
    return sorted(set(kopf) | set(quer))


def _datei_stand(schluessel: list[str]) -> dict[str, tuple[int, date | None]]:
    """Zeilenzahl und letzter Bar je Instrument — aus den Dateien selbst.

    Eine Abfrage über die betroffenen Partitionen statt einer je Instrument,
    und nur über die Spalte ``date``: DuckDB liest Parquet spaltenweise, der
    Rest der Datei wird nicht angefasst. ``instrument`` kommt aus dem
    Hive-Pfad, denn ``PARTITION_BY`` nimmt die Spalte aus den Daten heraus.
    """
    if not schluessel:
        return {}
    pfade = [storage.cache_path(f"{RESOLVED_PREFIX}/instrument={k}/*.parquet") for k in schluessel]
    con = storage._duckdb_conn()
    try:
        df = con.execute(
            "SELECT instrument, COUNT(*) AS n, MAX(date) AS letzter "
            "FROM read_parquet(?, hive_partitioning=true) GROUP BY instrument",
            [pfade],
        ).df()
    finally:
        con.close()

    out: dict[str, tuple[int, date | None]] = {}
    for r in df.itertuples(index=False):
        letzter = pd.to_datetime(r.letzter).date() if pd.notna(r.letzter) else None
        out[str(r.instrument)] = (int(r.n), letzter)
    return out


def audit_materialised(karte: pd.DataFrame, *, n: int = 40) -> Materialisierungsbefund:
    """Hält die Kursdatei, was das Manifest über sie behauptet?

    **Warum diese Prüfung existiert.** Das Manifest und die materialisierten
    Kursdateien sind zwei Stände, die auseinanderlaufen können, ohne dass
    irgendwo etwas rot wird — und am 2026-08-26 haben sie das getan: für AAPL
    versprach die Karte 4.398 Bars bis 2013-09-23, die Datei hatte 1.683 bis
    2011-08-25 (#298). Sichtbar war nichts: `/market/<symbol>` liest die
    Coverage-Zeile aus dem Manifest und zeichnet die Kurve aus der Datei, also
    zeigte die Oberfläche eine Zusage neben einer Kurve, die sie nicht hält.

    ``build_resolved.py --status`` prüfte bis dahin nur die *Karte* gegen den
    Rohbestand — die Richtung „Datei gegen Karte" stellte niemand, obwohl die
    Zahl in beiden Quellen bereits steht.

    **Stichprobe, und das ausdrücklich.** Ein Vollabgleich wäre ein Roundtrip
    je Instrument; bei 62.152 Instrumenten gegen R2 ist das kein Statusbericht
    mehr. Der Fehler, um den es geht, ist ohnehin systematisch: eine veraltete
    Schicht 2 ist nicht bei einzelnen Reihen alt, sondern bei allen, deren
    Fenster über das damalige Lake-Ende reicht. Eine Stichprobe von einigen
    Dutzend findet das zuverlässig — was sie nicht kann, ist eine
    Unauffälligkeit auf den ganzen Bestand hochrechnen, und genau so wird sie
    auch berichtet.

    Nicht materialisierte Instrumente kommen nicht vor. Eine fehlende Datei ist
    kein Widerspruch, sondern eine Entscheidung (``--top`` statt ``--all``);
    verwaiste Schlüssel beantwortet ``stale_keys``.
    """
    if karte.empty:
        return Materialisierungsbefund(geprueft=0, brueche=[])

    keys = stichprobe(karte, n=n)
    if not keys:
        return Materialisierungsbefund(geprueft=0, brueche=[])

    stand = _datei_stand(keys)
    zeilen = karte.set_index(karte["instrument"].astype(str))

    brueche: list[Bruch] = []
    for k in keys:
        vorhanden, reicht_bis = stand.get(k, (0, None))
        zeile = zeilen.loc[k]
        versprochen = int(zeile["n_bars"])
        if vorhanden == versprochen:
            continue
        brueche.append(
            Bruch(
                instrument=k,
                versprochen=versprochen,
                vorhanden=vorhanden,
                verspricht_bis=zeile["last"],
                reicht_bis=reicht_bis,
            )
        )

    brueche.sort(key=lambda b: (-abs(b.fehlend), b.instrument))
    return Materialisierungsbefund(geprueft=len(keys), brueche=brueche)


# ---------------------------------------------------------------------------
# Ticker → CIK, mit Zeitbezug
#
# Dieselbe Falle wie bei den Kursen, eine Ebene höher. SECs
# `company_tickers.json` ist der **heutige** Stand: `BBBY` zeigt darin auf
# Overstock, weil die Firma die Marke aus der Insolvenzmasse kaufte. Wer für
# einen Backtest über 2007 danach fragt, bekommt die Bilanzzahlen der
# Nachfolgefirma auf den Kursen der alten — zwei Fehlzuordnungen, die sich
# gegenseitig plausibel machen.
#
# **Was hier geht und was nicht.** Die SEC liefert keine historische
# Ticker→CIK-Karte; `formerNames` in `submissions` führt frühere *Firmennamen*,
# nicht frühere Ticker. Eine tote Firma über ihren damaligen Ticker
# nachzuschlagen ist damit von EDGAR aus nicht möglich.
#
# Erkennen lässt sich der gefährliche Fall trotzdem — aus **unseren eigenen**
# Kursdaten: Schicht 2 weiß, dass `BBBY` zwei Segmente hat und welches davon
# abgelöst ist. Fällt der Stichtag in ein abgelöstes Segment, dann beschreibt
# die Heute-Karte per Definition eine andere Firma, und die Antwort ist
# `recycled` statt einer Zahl.
#
# Das ist dieselbe Haltung wie bei `resolve_symbols`: **keine Identität
# erfinden.** Lieber „unbekannt" als der falsche Konzern.


#: Auflösungsergebnisse, die ein Backtest verwenden darf.
USABLE_CIK_STATUS = frozenset({"confirmed", "unverified", "resolved_by_name"})

#: Lake-Pfad der Namenskarte aus `scripts/build_cik_map.py`.
CIK_HISTORY_PATH = "cik_history/_map.parquet"


def _history_for(schluessel: str) -> pd.DataFrame:
    """Nur die Zeilen zu **einem** Namensschlüssel — gezielt, nicht alles.

    **Warum das keine gecachte Volltabelle sein darf.** Die Karte hat 1.054.038
    Zeilen; sie als Modulvariable zu halten kostet im API-Prozess dreistellige
    Megabyte. Der Container hat 512 MB, und ein Prozess, der zu viel hält, wird
    nicht mit einer Fehlermeldung beendet, sondern hart getötet — im Log steht
    dann ein Neustart ohne Ursache, genau das Bild aus den Render-Logs vom
    2026-08-15.

    DuckDB liest die Parquet-Datei spaltenweise und filtert vor dem
    Materialisieren; zurück kommen die wenigen Zeilen, die der Schlüssel trifft.
    Derselbe Weg wie `storage.read_symbols` für Kurse.
    """
    spalten = ["cik", "name", "name_norm", "valid_from", "valid_to", "is_former", "tickers"]
    pfad = storage.cache_path(CIK_HISTORY_PATH)
    if not storage.exists(pfad):
        return pd.DataFrame(columns=spalten)

    con = storage._duckdb_conn()
    try:
        return con.execute(
            "SELECT cik, name, name_norm, valid_from, valid_to "
            "FROM read_parquet(?) WHERE name_norm = ?",
            [pfad, schluessel],
        ).df()
    finally:
        con.close()


def cik_by_name(
    name: str,
    as_of: date,
    *,
    history: pd.DataFrame | None = None,
) -> tuple[str | None, str]:
    """Firmenname zum Stichtag → CIK, plus Begründung. `None` heißt: kein Urteil.

    **Warum der Stichtag Teil der Frage ist.** Ein Name gehört nicht einer
    Firma, sondern einer Firma *in einem Zeitraum*. PineBridge Securities hiess
    bis 2009 AIG Equity Sales; wer den Namen ohne Datum nachschlägt, bekommt
    beide und muss raten.

    **Und warum Mehrdeutigkeit hier keine Auswahl auslöst.** Gemessen am
    2026-08-15 über 8.045 delistete Common Stocks: 641 Namen tragen mehr als
    einen Filer, und nur 66 davon lassen sich über den Zeitraum trennen. Der
    Rest sind **gleichzeitige** Co-Filer — Mutter und Finanztochter unter
    nahezu demselben Namen (`Noble Corporation plc`, fünf CIKs). Sich dort
    einen zu nehmen hiesse, mit gleicher Wahrscheinlichkeit die Bilanz der
    Holding oder die der Emissionstochter zu bekommen. Beides sieht plausibel
    aus, eines ist falsch — genau der Fehlertyp, gegen den diese Schicht steht.
    """
    # Lokal importiert wie `ticker_to_cik` weiter unten: `edgar` zieht httpx
    # nach, und resolve.py wird auch dort geladen, wo kein Netz im Spiel ist.
    from quantrace.providers.edgar import normalise_company_name

    schluessel = normalise_company_name(name)
    if not schluessel:
        return None, "Name ergibt keinen vergleichbaren Schlüssel."

    if history is None:
        treffer = _history_for(schluessel)
    else:
        treffer = history[history["name_norm"].astype(str) == schluessel]
    if treffer.empty:
        return None, (
            f"Kein SEC-Filer unter '{schluessel}'. Fehlt die Karte im Lake, baut "
            "`python scripts/build_cik_map.py --zip submissions.zip` sie."
        )

    stichtag = as_of.isoformat()
    passend = treffer[
        treffer["valid_from"].isna() | (treffer["valid_from"].astype(str).str[:10] <= stichtag)
    ]
    passend = passend[
        passend["valid_to"].isna() | (passend["valid_to"].astype(str).str[:10] >= stichtag)
    ]
    if passend.empty:
        return None, (
            f"'{schluessel}' ist bei der SEC bekannt, aber zu keinem Zeitpunkt "
            f"um den {as_of} — die Namensfenster liegen daneben."
        )

    kandidaten = sorted({str(c) for c in passend["cik"]})
    if len(kandidaten) > 1:
        return None, (
            f"{len(kandidaten)} Filer trugen am {as_of} den Namen '{schluessel}' "
            f"({', '.join(kandidaten[:4])}…). Meist Mutter und Finanztochter, die "
            "gemeinsam einreichen. Einen davon zu wählen wäre geraten."
        )

    zeile = passend.iloc[0]
    return str(kandidaten[0]), (
        f"Über den Firmennamen aufgelöst: '{zeile['name']}' war am {as_of} "
        f"bei der SEC unter CIK {kandidaten[0]} eingetragen."
    )


@dataclass(frozen=True)
class CikResolution:
    """Wem gehörte dieser Ticker am Stichtag — und wie sicher wissen wir das?

    ``status``
        ``confirmed``
            Der Stichtag fällt in das **aktive** Segment des Codes; die
            Heute-Karte beschreibt also dieselbe Firma.
        ``recycled``
            Der Stichtag fällt in ein **abgelöstes** Segment. Die Heute-Karte
            zeigt auf die Nachfolgefirma — ``cik`` bleibt ``None``.
        ``unknown``
            Kein CIK für diesen Ticker. Meist eine Firma, die nicht mehr
            existiert und deren Kürzel niemand übernommen hat (LEH).
        ``unverified``
            Schicht 2 ist nicht gebaut oder kennt den Code nicht — die
            Recycling-Prüfung war nicht möglich. Der CIK steht trotzdem da,
            aber als *ungeprüfte* Angabe.
    """

    code: str
    as_of: date
    cik: str | None
    status: str
    reason: str

    @property
    def usable(self) -> bool:
        return self.cik is not None and self.status in USABLE_CIK_STATUS


def _cik_ueber_namen(
    code: str,
    as_of: date,
    name_lookup: Callable[[str, date], str | None] | None,
    history: pd.DataFrame | None,
) -> CikResolution | None:
    """Der Namensweg — greift **nur**, wo der Ticker-Weg schweigt (#256).

    Gibt ``None`` zurück, wenn er nichts beitragen kann; dann bleibt es beim
    bisherigen Verhalten. Er kann den Ticker-Weg also nie überstimmen, nur eine
    Lücke füllen.

    Gemessen am 2026-08-15: über 8.045 delistete Common Stocks löst er 67,6 %
    eindeutig auf, wo heute **null** aufgelöst werden. Die 8 % mehrdeutigen
    bleiben ungelöst, und das ist Absicht — `cik_by_name` erklärt, warum ein
    Ratespiel dort teurer wäre als eine Lücke.

    ``resolved_by_name`` ist bewusst ein eigener Status und nicht ``confirmed``:
    die Zuordnung stammt aus einem Namensabgleich, nicht aus SECs eigener
    Ticker-Karte. Wer das Ergebnis später anzweifelt, soll am Status sehen,
    welchen Weg es genommen hat — dieselbe Disziplin wie ``identity_source``
    und ``Adjustment.status``.
    """
    if name_lookup is None:
        return None
    name = name_lookup(code, as_of)
    if not name:
        return None

    cik, begruendung = cik_by_name(name, as_of, history=history)
    if cik is None:
        log.debug("Namensweg für %s am %s ohne Ergebnis: %s", code, as_of, begruendung)
        return None

    return CikResolution(
        code=code, as_of=as_of, cik=cik, status="resolved_by_name", reason=begruendung
    )


def resolve_cik(
    code: str,
    as_of: date,
    *,
    cik_lookup: Callable[[str], str | None] | None = None,
    manifest: pd.DataFrame | None = None,
    name_lookup: Callable[[str, date], str | None] | None = None,
    cik_history: pd.DataFrame | None = None,
) -> CikResolution:
    """CIK eines Tickers **zum Stichtag** — oder die Begründung, warum keiner.

    ``cik_lookup`` ist injizierbar, damit Tests ohne Netz auskommen; per
    Vorgabe ist es ``edgar.ticker_to_cik``.
    """
    code = code.strip().upper()

    if cik_lookup is None:
        from quantrace.providers.edgar import ticker_to_cik

        cik_lookup = ticker_to_cik

    karte = read_manifest() if manifest is None else manifest
    segmente = karte[karte["code"].astype(str).str.upper() == code] if not karte.empty else karte

    # Der gefährliche Fall zuerst: liegt der Stichtag in einem abgelösten
    # Segment, ist die Heute-Karte über eine andere Firma. Erst gar keinen CIK
    # nachschlagen — eine Zahl, die man nicht benutzen darf, lädt zum Benutzen
    # ein.
    if not segmente.empty:
        passend = segmente[(segmente["first"] <= as_of) & (segmente["last"] >= as_of)]
        if not passend.empty and bool(passend.iloc[0]["superseded"]):
            zeile = passend.iloc[0]
            ueber_namen = _cik_ueber_namen(code, as_of, name_lookup, cik_history)
            if ueber_namen is not None:
                return ueber_namen
            return CikResolution(
                code=code,
                as_of=as_of,
                cik=None,
                status="recycled",
                reason=(
                    f"Am {as_of} gehörte '{code}' zu einem später abgelösten "
                    f"Segment ({zeile['first']}…{zeile['last']}, "
                    f"{zeile['instrument']}). SECs Ticker-Karte beschreibt die "
                    "Nachfolgefirma — deren Bilanz auf diesen Kursen wäre eine "
                    "erfundene Zuordnung."
                ),
            )

    cik = cik_lookup(code)
    if cik is None:
        ueber_namen = _cik_ueber_namen(code, as_of, name_lookup, cik_history)
        if ueber_namen is not None:
            return ueber_namen
        return CikResolution(
            code=code,
            as_of=as_of,
            cik=None,
            status="unknown",
            reason=(
                f"Kein CIK für '{code}' in SECs Ticker-Karte. Die Karte führt nur "
                "aktuelle Filer; eine Firma, die vor dem Stichtag verschwand und "
                "deren Kürzel niemand übernahm, steht dort nicht mehr."
            ),
        )

    if segmente.empty:
        return CikResolution(
            code=code,
            as_of=as_of,
            cik=cik,
            status="unverified",
            reason=(
                f"Schicht 2 kennt '{code}' nicht — ob das Kürzel bis heute "
                "derselben Firma gehört, ist damit ungeprüft. "
                "'python scripts/build_resolved.py --all' beantwortet das."
            ),
        )

    return CikResolution(
        code=code,
        as_of=as_of,
        cik=cik,
        status="confirmed",
        reason=f"'{code}' gehört am {as_of} zum aktiven Segment.",
    )


__all__ = [
    "CIK_HISTORY_PATH",
    "DEFAULT_ACTIVE_TOLERANCE_DAYS",
    "DEFAULT_GAP_TRADING_DAYS",
    "MANIFEST_PATH",
    "RESOLVED_PREFIX",
    "USABLE_CIK_STATUS",
    "AmbiguousCodeError",
    "CikResolution",
    "IdentityMap",
    "PruneRefusedError",
    "Segment",
    "build_identity_map",
    "cik_by_name",
    "code_calendar",
    "find_codes",
    "materialise",
    "materialised_keys",
    "prune_stale",
    "read_manifest",
    "resolve_cik",
    "resolve_symbols",
    "segment_codes",
    "segments_from_lake",
    "stale_keys",
    "write_manifest",
]
