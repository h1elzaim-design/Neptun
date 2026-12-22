"""Standardisierte Datenobjekte für den gesamten Research-Workflow.

Alle Agenten (Data, Research, Backtest, Evaluation, Knowledge) sprechen
ausschließlich über diese Modelle miteinander. Wenn ein Feld fehlt, ist das
ein Architekturentscheid, kein Implementierungsdetail.

Pandas-Import-Hinweis
---------------------
`pandas` wird hier NICHT auf Modul-Ebene importiert. Die API lädt models.py
beim Router-Import (FastAPI); ein Top-Level `import pandas` würde ~150 MB RSS
sofort allozieren und Render Free (512 MB) beim Start OOM-killen.

pd.DataFrame bleibt als Laufzeit-Typ vollständig unterstützt — Code der
eklatant mit MarketData.frame arbeitet, hat pandas sowieso installiert und
importiert es selbst. Hier nur TYPE_CHECKING-Guard für Typ-Annotationen.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, date, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from quantrace.calendars import DEFAULT_CALENDAR, get_calendar
from quantrace.calendars import periods_per_year as _ppy
from quantrace.herkunft import Herkunft
from quantrace.vault_layout import DEFAULT_PURPOSE, Purpose, note_path

if TYPE_CHECKING:
    pass


class Timeframe(str, Enum):
    DAILY = "1d"
    HOURLY = "1h"
    MINUTE = "1m"


class StrategyStatus(str, Enum):
    DRAFT = "draft"
    TEST = "test"
    REVIEW = "review"
    APPROVED = "approved"
    REJECTED = "rejected"


class DataCoverage(BaseModel):
    """Was angefordert wurde und was wirklich da war (#307).

    **Der Fehler, gegen den das gebaut ist.** Ein Sweep über
    ``2000-01-03 … 2019-03-01`` rechnete am 2026-08-30 auf Daten, die am
    2015-02-04 endeten — vier Jahre und 1.024 Handelstage kürzer. Gemeldet
    wurde das als ``WARNING`` im Log, also an einer Stelle, die niemand liest,
    der später die Zahl ansieht. Der Dateiname trug weiter das angeforderte
    Fenster, die Vault-Note auch, und die neun Sharpe-Werte standen ohne
    Vorbehalt daneben.

    Der Unterschied zu den vorhandenen Feldern ist genau der Punkt:
    ``BacktestResult.start/end`` sind längst die *tatsächlichen* Grenzen — nur
    stand nirgends, dass sie von den angeforderten abweichen. Ein Leser, der
    beide nicht nebeneinander sieht, kann den Unterschied nicht bemerken.
    Deshalb tragen Ergebnisse beides, und ``shortfall()`` sagt es in einem Satz.

    ``missing_symbols`` gehört dazu, weil es dieselbe Art von Lücke ist: ein
    Universum aus 16 ETFs, von denen 15 Daten haben, ist ein anderes Universum
    — und XLRE fehlte in genau dem Lauf, der oben gemeint ist.

    ``unusable_symbols`` steht daneben und **nicht** darin: „nie geladen" und
    „geladen und verworfen" sehen in einer Symbolliste gleich aus und bedeuten
    Verschiedenes. Das eine ist eine Lücke im Lake und normal; das andere ist
    ein Datenfehler mit Namen und Grund, und er stellt oft mehr in Frage als
    das eine Papier — ein defekter Aktionseintrag zeigt auf denselben Feed,
    aus dem auch die übrigen adjustiert wurden.
    """

    requested_start: date
    requested_end: date
    actual_start: date
    actual_end: date
    #: Symbole des Universums, für die im Fenster **keine** Daten lagen.
    missing_symbols: list[str] = Field(default_factory=list)
    #: Symbole, die geladen und wegen eines Datenfehlers verworfen wurden:
    #: Symbol → Befund (#312, #322). Bis zum 2026-09-06 endete diese Auskunft
    #: im CLI-Ausdruck; im Ergebnis-JSON stand sie nicht, und damit war sie am
    #: Tag danach weg.
    unusable_symbols: dict[str, str] = Field(default_factory=dict)
    n_symbols_requested: int = 0
    n_symbols_loaded: int = 0

    @property
    def truncated_start(self) -> bool:
        return self.actual_start > self.requested_start

    @property
    def truncated_end(self) -> bool:
        return self.actual_end < self.requested_end

    @property
    def complete(self) -> bool:
        """Alles da: volles Fenster **und** alle Symbole.

        Ein verworfenes Symbol zählt hier wie ein fehlendes. Gerechnet wurde
        ohne es, und das ist die Frage, die diese Eigenschaft beantwortet —
        *warum* es fehlt, sagt ``shortfall()``.
        """
        return not (
            self.truncated_start
            or self.truncated_end
            or self.missing_symbols
            or self.unusable_symbols
        )

    def shortfall(self) -> str | None:
        """Ein Satz für Log, CLI, Note und UI — oder ``None``, wenn nichts fehlt.

        Bewusst ein Satz und nicht ein Flag: wer ``complete=False`` liest, weiß
        noch nicht, ob ihm vier Jahre am Ende oder ein Symbol von sechzehn
        fehlen, und die beiden führen zu verschiedenen Entscheidungen.
        """
        if self.complete:
            return None
        teile: list[str] = []
        if self.truncated_start:
            fehlt = (self.actual_start - self.requested_start).days
            teile.append(
                f"beginnt erst {self.actual_start} statt {self.requested_start} "
                f"({fehlt} Kalendertage fehlen am Anfang)"
            )
        if self.truncated_end:
            fehlt = (self.requested_end - self.actual_end).days
            teile.append(
                f"endet schon {self.actual_end} statt {self.requested_end} "
                f"({fehlt} Kalendertage fehlen am Ende)"
            )
        if self.missing_symbols:
            teile.append(
                f"{len(self.missing_symbols)} von {self.n_symbols_requested} Symbolen "
                f"ohne Daten: {', '.join(self.missing_symbols)}"
            )
        if self.unusable_symbols:
            # Mit Grund, nicht bloss mit Namen: „AAA fehlt" führt zur Suche im
            # Lake, „AAA: high < low" zur richtigen Stelle im Feed.
            benannt = "; ".join(f"{s} ({g})" for s, g in sorted(self.unusable_symbols.items())[:5])
            rest = len(self.unusable_symbols) - 5
            teile.append(
                f"{len(self.unusable_symbols)} von {self.n_symbols_requested} Symbolen "
                f"wegen Datenfehlern verworfen: {benannt}"
                + (f" … und {rest} weitere" if rest > 0 else "")
            )
        # Der Einstieg sagt, *was* kurz ist: ein volles Fenster mit fehlenden
        # Papieren ist eine andere Aussage als ein abgeschnittener Zeitraum.
        einstieg = (
            "Gerechnet wurde auf weniger als angefordert"
            if self.truncated_start or self.truncated_end
            else "Zeitraum vollständig, aber nicht alle Papiere"
        )
        return einstieg + " — " + "; ".join(teile) + "."


def _inhalt_hash(frame: Any) -> str:
    """Hash über **jeden** Wert, dazu Index und Spalten.

    Bis 2026-12-22 gingen nur Form, Ränder und letzte Zeile ein: 100 Tage in der
    Mitte geviertelt ergaben denselben Hash (Befund 13). In Zeilenblöcken, damit
    der Rahmen nicht als Ganzes kopiert wird (bei 2.000 Papieren 550 MB).
    """
    import numpy as _np

    digest = hashlib.sha256()
    digest.update(repr([tuple(map(str, c)) if isinstance(c, tuple) else str(c) for c in frame.columns]).encode())
    digest.update(_np.asarray(frame.index.values).astype("datetime64[ns]").tobytes())
    for von in range(0, len(frame), 256):
        block = frame.iloc[von : von + 256].to_numpy(dtype=float, na_value=_np.nan)
        # Ein NaN hat viele Bitmuster; gemeint ist immer dasselbe Loch.
        digest.update(_np.where(_np.isnan(block), _np.nan, block).tobytes())
    return digest.hexdigest()[:16]


class MarketData(BaseModel):
    """OHLCV-Bündel für ein Universum, normalisiert und versioniert.

    Die Daten selbst werden NICHT serialisiert — nur die Metadaten und ein
    Hash über den Inhalt. Die DataFrames bleiben on disk (Parquet) oder
    in-memory.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    universe: str = Field(..., description="Logischer Universumsname, z.B. 'sp500_etfs'")
    symbols: list[str]
    timeframe: Timeframe
    start: date
    end: date
    provider: str = Field(..., description="OpenBB-Provider, z.B. 'yfinance', 'fmp'")
    adjusted: bool = True
    #: Handelskalender des Universums (#184). Aus `data/universes/*.yaml`.
    calendar: str = Field(
        default=DEFAULT_CALENDAR,
        description="us_equity | crypto_24_7 — bestimmt die Annualisierung.",
    )
    #: Kostenklasse für Symbole ohne eigenen Eintrag in `config/costs.yaml`.
    #: Gesetzt von **konstruierten** Universen (`cost_class:` im YAML), deren
    #: Mitglieder eine Regel bestimmt statt eine Hand. Ohne diesen Wert fiele
    #: ein Korb aus hunderten Small Caps auf `default_class` zurück — und das
    #: ist das *günstigste* Profil der Datei.
    cost_class: str | None = Field(
        default=None,
        description="Fallback-Kostenklasse aus dem Universe-YAML (konstruierte Universen).",
    )
    #: Symbole des Universums, für die im Fenster keine Reihe geladen wurde
    #: (#307). Der Loader wusste das immer und schrieb es ins Log; von dort
    #: kam es nie bis zum Ergebnis. Leere Liste heißt: alle da.
    missing_symbols: list[str] = Field(default_factory=list)
    #: Erlös-Annahme je Symbol beim Zwangsverkauf, wo der Katalog eine hat
    #: (#318). Schlägt ``BacktestConfig.delisting_return``, das nur die Vorgabe
    #: für den unbekannten Fall ist.
    #:
    #: Gefüllt wird ausschließlich, was der Katalog **widerlegt**: ein Symbol,
    #: dessen Reihe im Rahmen endet, dessen Instrument aber nach dem Fenster
    #: noch Kurse führt, ist nicht gestorben — dort steht ``0.0``. Der
    #: umgekehrte Fall bleibt leer und fällt auf die vorsichtige Vorgabe
    #: zurück; ein Eintrag hier ist eine Aussage, kein Platzhalter.
    delisting_returns: dict[str, float] = Field(default_factory=dict)
    #: Symbole, die geladen wurden und **verworfen** sind: Symbol → Befund
    #: (#322). Getrennt von ``missing_symbols``, weil es etwas anderes heisst —
    #: dort lag nichts, hier lag etwas Kaputtes. Wer die Kennzahlen später
    #: liest, muss „nie geladen" von „geladen und verworfen" unterscheiden
    #: können; beides sieht in einer Symbolliste gleich aus.
    unusable_symbols: dict[str, str] = Field(default_factory=dict)
    frame: Any = Field(..., exclude=True)  # pd.DataFrame — lazy import, see module docstring
    #: Boolesche Maske (Index × Symbol): **durfte** dieses Papier an diesem Bar
    #: gehalten werden? Gesetzt von zeitvariablen Universen (#255); ``None``
    #: heißt „immer", der Normalfall.
    #:
    #: Bewusst getrennt von ``NaN`` im Rahmen. Beides sieht in den Kursen
    #: gleich aus und bedeutet Verschiedenes: ``NaN`` heißt „kein Kurs
    #: beobachtet" (Handelsaussetzung, fehlende Partition, Delisting),
    #: ``tradable=False`` heißt „gehört an diesem Tag nicht zum Universum".
    #: Der Backtest muss darauf verschieden reagieren — eine Lücke wird
    #: durchgehalten, ein Ausscheiden wird verkauft —, und aus einer
    #: NaN-Zelle allein lässt sich die Ursache nicht ablesen.
    tradable: Any | None = Field(default=None, exclude=True)
    #: Erster Tag, an dem gehandelt und gewertet wird. Der Rahmen darf früher
    #: beginnen: die Bars davor sind Vorlauf, aus dem Indikatoren rechnen.
    #: ``None`` heißt „ab dem ersten Bar" (docs/ENTSCHEIDUNGSPRUEFUNG.md, Befund 5).
    handel_ab: date | None = None
    content_hash: str = ""

    @property
    def handelsindex(self) -> Any:
        """Die gewerteten Bars, ohne den Vorlauf."""
        import pandas as _pd

        index = self.frame.index
        return index if self.handel_ab is None else index[index >= _pd.Timestamp(self.handel_ab)]

    @field_validator("calendar")
    @classmethod
    def _calendar_must_be_known(cls, v: str) -> str:
        """Tippfehler früh abfangen. Ein unbekannter Kalender darf nicht still
        auf den Default zurückfallen — dann wäre die Annualisierung falsch,
        ohne dass es jemand merkt."""
        return get_calendar(v).name

    @property
    def coverage(self) -> DataCoverage:
        """Angefordertes gegen tatsächliches Fenster (#307).

        ``start``/``end`` sind das, was der Aufrufer wollte; der Rahmen ist,
        was der Lake hergab. Abgeleitet statt gespeichert — zwei Felder, die
        dasselbe behaupten, laufen auseinander.
        """
        return DataCoverage(
            requested_start=self.start,
            requested_end=self.end,
            actual_start=self.handelsindex[0].date(),
            actual_end=self.frame.index[-1].date(),
            missing_symbols=list(self.missing_symbols),
            unusable_symbols=dict(self.unusable_symbols),
            # **Verworfene zählen zur Anforderung.** Sie stehen weder in
            # `symbols` noch in `missing_symbols` — ohne den dritten Summanden
            # schrumpfte die angeforderte Zahl still mit jedem Ausschluss, und
            # „950 von 950" hätte über ein Papier hinweggelesen, das da war.
            n_symbols_requested=(
                len(self.symbols) + len(self.missing_symbols) + len(self.unusable_symbols)
            ),
            n_symbols_loaded=len(self.symbols),
        )

    @property
    def periods_per_year(self) -> float:
        """Perioden pro Jahr — **abgeleitet**, kein eigenes Feld.

        Als Feld könnte es vom `calendar` abweichen, und genau diese Art von
        stiller Divergenz ist der Fehler, den #184 beseitigt. Es gibt eine
        Wahrheit: den Kalender.
        """
        return _ppy(self.calendar)

    @field_validator("frame")
    @classmethod
    def _frame_must_have_ohlcv(cls, v: Any) -> Any:
        required = {"open", "high", "low", "close", "volume"}
        cols_lower = {
            c.lower() if isinstance(c, str) else c for c in v.columns.get_level_values(-1)
        }
        missing = required - cols_lower
        if missing:
            raise ValueError(f"MarketData.frame fehlt OHLCV-Spalten: {missing}")
        # DatetimeIndex check — import pandas lazily only when validator actually runs
        import pandas as _pd
        if not isinstance(v.index, _pd.DatetimeIndex):
            raise ValueError("MarketData.frame muss DatetimeIndex haben")
        return v.sort_index()

    def model_post_init(self, __context: Any) -> None:
        if not self.content_hash:
            object.__setattr__(self, "content_hash", _inhalt_hash(self.frame))


class StrategySpec(BaseModel):
    """Deklarative Strategie-Beschreibung — kein Code, sondern Vertrag."""

    strategy_id: str = Field(..., pattern=r"^[a-z0-9_.\-]+$")
    name: str
    class_path: str = Field(
        ..., description="Dotted path: quantrace.strategies.sma_crossover:SmaCrossover"
    )
    strategy_class: Literal[
        "trend_following", "mean_reversion", "momentum", "cross_sectional", "volatility", "custom"
    ]
    universe: str
    timeframe: Timeframe
    params: dict[str, Any] = Field(default_factory=dict)
    param_space: dict[str, list[Any]] = Field(default_factory=dict, description="Für Sweeps")
    #: Welche Parameter **Bars zurückblicken** — die Angabe, aus der das
    #: Walk-Forward-Embargo entsteht (#320).
    #:
    #: **Warum das deklariert gehört statt geraten.** Ohne die Angabe nimmt
    #: ``walk_forward._infer_embargo`` die grösste ganze Zahl im
    #: ``param_space``. Das trifft, solange dort nur Lookbacks stehen, und geht
    #: in beide Richtungen schief, sobald etwas anderes dazukommt:
    #:
    #: * ``n_positions: [10, 50, 500]`` erzeugt ein Embargo von 500 Bars — zwei
    #:   Jahre, die aus jedem Fold fallen. Weil ``min_train`` mitwächst und
    #:   degenerierte Folds übersprungen werden, verschwindet ein Teil der
    #:   Validierung **still**.
    #: * Ein Lookback als Float (``halflife: 20.5``) wird verworfen, und der
    #:   OOS-Rand ist undicht — genau der Leak, gegen den das Embargo steht.
    #:
    #: **``None`` heisst „nicht deklariert", ein leeres Tupel heisst
    #: „blickt nachweislich nicht zurück".** Die beiden auseinanderzuhalten ist
    #: der Punkt: ``buy_and_hold`` braucht kein Embargo und soll dafür keine
    #: Warnung bekommen, während eine vergessene Deklaration genau eine
    #: braucht. Ein blosses ``()`` als Vorgabe machte beides ununterscheidbar.
    lookback_keys: tuple[str, ...] | None = None
    description: str = ""
    risks: list[str] = Field(default_factory=list)
    status: StrategyStatus = StrategyStatus.DRAFT


class SymbolCosts(BaseModel):
    """Aufgelöste Kosten eines Symbols (pro Order-Seite, in Basispunkten).

    Effektive Slippage pro Seite = ``slippage_bps + spread_bps / 2`` (Market-
    Order kreuzt den halben Spread; slippage_bps ist der Impact obendrauf).
    """

    asset_class: str
    fees_bps: float
    slippage_bps: float
    spread_bps: float

    @property
    def effective_slippage_bps(self) -> float:
        return self.slippage_bps + self.spread_bps / 2.0

    @property
    def total_per_side_bps(self) -> float:
        return self.fees_bps + self.effective_slippage_bps


# Einzige Quelle der erlaubten Kostenmodelle — CLI und Pipeline validieren
# gegen diese Konstante statt eigener String-Listen.
COST_MODELS: tuple[str, ...] = ("flat", "per_asset_class")

# Einzige Quelle der erlaubten Kapitalmodelle (gleiche Konvention wie COST_MODELS).
CAPITAL_MODELS: tuple[str, ...] = ("shared", "independent")


class BacktestConfig(BaseModel):
    """Reproduzierbare Backtest-Annahmen. Wer hier rumdreht, dreht am Ergebnis."""

    # Vom Runner aus den Marktdaten ergänzt. None heißt bei alten Ergebnissen
    # unbekannt, ein leeres Mapping bedeutet keine symbolweisen Ausnahmen.
    calendar: str | None = None
    delisting_returns: dict[str, float] | None = None
    risk_free_note: str | None = None

    cash: float = 100_000.0
    # Pro Order-Seite: vectorbt belastet `fees` bei Entry UND Exit — 2.0 hier
    # heißt 4 bps round-trip. Gleiche Konvention wie SymbolCosts.
    fees_bps: float = Field(2.0, description="Fee in basis points per order side")
    slippage_bps: float = 5.0
    # "flat": fees_bps/slippage_bps für alle Symbole, ohne Spread. Nur noch auf
    # ausdrücklichen Wunsch (seit 2026-12-22): pauschal 7 bps je Seite gegen
    # 9,5 bei `us_equity_liquid` machten aus einem Rückstand auf Buy-and-Hold
    # einen Vorsprung (docs/ENTSCHEIDUNGSPRUEFUNG.md, Befund 2).
    # "per_asset_class" (Default): der Runner löst pro Symbol Fees/Slippage/Spread aus
    # config/costs.yaml auf (Klassifikation + Profile) und rechnet mit
    # per-Spalte-Kosten; die aufgelöste Tabelle landet in `symbol_costs`,
    # damit das persistierte Ergebnis seine Kosten-Annahmen dokumentiert.
    cost_model: Literal["flat", "per_asset_class"] = "per_asset_class"
    # Vorbelegt → gewinnt gegen config/costs.yaml (explizites Override, z.B.
    # für Stress-Szenarien); sonst füllt der Runner das Feld beim Auflösen.
    symbol_costs: dict[str, SymbolCosts] | None = None
    # "shared" (Default): EIN Konto für alle Symbole. Das Kapital konkurriert um
    # einen Pool und wird gleichgewichtet über die gerade aktiven Positionen
    # verteilt (k aktive → je size/k des Kontowerts; k=0 → Cash). Umgeschichtet
    # wird nur, wenn sich die Signal-Mitgliedschaft ändert — dazwischen driften
    # die Gewichte mit dem Markt. Bestehende Positionen werden auch dann nur
    # angefasst, wenn sie weit genug vom Ziel weg sind, siehe `rebalance_band`. `size_type` ist in diesem Modell ohne Wirkung.
    # "independent": Rollback auf die alte Semantik — jede Spalte backtestet mit
    # dem vollen `cash` als eigenes Konto, Equity = Mittelwert der Sleeves
    # (kein geteiltes Kapital, keine Kapazitäts-Restriktion). Siehe ADR-003.
    capital_model: Literal["shared", "independent"] = "shared"
    # Nur im independent-Modell (und für Einzel-Symbol-Läufe) wirksam.
    size_type: Literal["percent", "value", "shares"] = "percent"
    # In beiden Modellen die investierte Obergrenze: shared hält 1−size als
    # Cash-Puffer (Fees/Slippage), independent nutzt size pro Sleeve-Order.
    size: float = 0.95
    #: Ab welcher relativen Abweichung vom Zielgewicht eine **bestehende**
    #: Position nachgezogen wird, wenn sich die Menge der Positionen ändert.
    #: Ohne Schwelle stellte jedes einzelne Signal alle anderen Positionen neu;
    #: bei 500 Papieren war das an 99 % der Tage der Fall und machte rund ein
    #: Drittel des Umschlags aus (docs/ENTSCHEIDUNGSPRUEFUNG.md, Befund 7).
    #: Eine Regel der Ausführung für **alle** Läufe, kein Suchparameter: wer sie
    #: je Strategie dreht, sucht mit, ohne dass es als Versuch zählt.
    rebalance_band: float = Field(0.20, ge=0.0, description="0 = bei jeder Änderung alles neu stellen")
    allow_shorts: bool = False
    freq: str = "1D"
    annualization: int = 252
    #: Was ein Delisting einbringt, relativ zum letzten beobachteten Schluss.
    #: ``-0.30`` heisst: die Zwangsschliessung fillt zu 70 % des letzten Prints.
    #:
    #: **Warum nicht 0.** Bis #318 wurde zum letzten beobachteten Schluss
    #: verkauft. Das ist der Kurs, zu dem zuletzt *jemand* gehandelt hat — nicht
    #: der Erlös. CRSP-Delisting-Renditen liegen bei performance-bedingten
    #: Streichungen im Mittel um -30 % (NYSE/AMEX) und darunter fuer NASDAQ/OTC,
    #: **zusaetzlich** zum letzten Print (Shumway 1997; Shumway & Warther 1999).
    #:
    #: Der Fehler wirkt einseitig nach oben und trifft bevorzugt Strategien, die
    #: Verlierer halten — also genau die, fuer die ein survivorship-freier
    #: Datensatz geladen wird. Survivorship im *Universum* loest der Screen;
    #: Survivorship im *Ausstieg* loest diese Zahl.
    #:
    #: Ohne bekannten Grund gilt die vorsichtige Annahme: dieselbe Abwaegung wie
    #: bei der Kostenklasse — zu teuer gerechnet verwirft eine gute Strategie,
    #: zu billig gerechnet gibt eine schlechte frei. Wo der Grund bekannt ist
    #: (Fusion, Uebernahme, freiwilliger Rueckzug), gehoert 0 dorthin, und zwar
    #: je Symbol ueber ``MarketData.delisting_returns``. Der Loader traegt sie
    #: fuer jedes Papier ein, das **ohne** Notlage endet
    #: (`data_agent.endet_in_notlage`): von 353 Mitgliedern des v3-Universums,
    #: die verschwanden, waren das 332, fast durchweg Fusionen.
    #: **Warum die -1 ausgeschlossen ist.** Der Abschlag wirkt als Faktor auf
    #: den Kurs, zu dem der Zwangsverkauf fillt; bei -1 ist dieser Kurs null,
    #: und eine Order zum Preis null ist keine Order — vectorbt weist sie ab
    #: (``order.price must be finite and greater than 0``). Ein Totalverlust
    #: wird deshalb als -0.999 geschrieben und nicht als -1. Der Unterschied
    #: ist in jeder Kennzahl unsichtbar und in der Ausfuehrung der zwischen
    #: einem Ergebnis und einem Abbruch.
    delisting_return: float = Field(
        -0.30,
        gt=-1.0,
        le=0.0,
        description=(
            "Rendite der Zwangsschliessung bei endgueltigem Delisting, relativ "
            "zum letzten beobachteten Schluss. 0 = zum letzten Print verkaufen. "
            "-1 ist ausgeschlossen: eine Order zum Preis null ist keine Order."
        ),
    )
    execution_lag: int = Field(
        1,
        ge=0,
        description=(
            "Bars between signal and fill. 1 (default) means a signal derived "
            "from bar t's close executes at t+1, eliminating same-bar "
            "look-ahead. Set 0 only for signals already lagged upstream."
        ),
    )
    #: Risikofreier Zins — **gegen 0**, für Sharpe *und* Cash (#316, Befund 4).
    #:
    #: Sharpe ist ``μ/σ·√P`` ohne Abzug, und vectorbt verzinst unangelegtes
    #: Kapital nicht. Beides stimmt, solange man es weiss, und beides verzerrt
    #: über 2000–2026 *regimeabhängig*: bei 5 % Zins sieht dieselbe Strategie um
    #: ``rf/σ`` besser aus, eine defensive verliert den Zinsertrag, den sie real
    #: gehabt hätte.
    #:
    #: **Warum ein Feld, das nur einen Wert kennt.** Bis hierher stand die
    #: Annahme im Docstring von ``annualised_sharpe`` und nirgends sonst — ein
    #: Ergebnis-JSON sagte nicht, wogegen seine Sharpe gemessen war. Jetzt trägt
    #: es sie. Ein anderer Wert ist nicht implementiert und wird **abgelehnt**,
    #: statt still ignoriert zu werden: eine Zahl im JSON, mit der nicht
    #: gerechnet wurde, wäre genau die Drift aus #317.
    #:
    #: Wer die Zinsreihe einbaut (FRED DGS3MO), macht daraus eine Reihe und
    #: kennzeichnet alte Ergebnisse über den Vorgabewert — sie sind dann als
    #: „gegen 0" erkennbar.
    risk_free_rate: Literal[0.0] = Field(
        0.0,
        description=(
            "Risikofreier Zins p.a. für Sharpe-Überschuss und Cash-Verzinsung. "
            "Implementiert ist nur 0: Sharpe gegen 0, Cash unverzinst."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _pauschalsaetze_meinen_flat(cls, data: Any) -> Any:
        """Wer Pauschalsätze nennt und kein Modell, meint ``flat``.

        ``per_asset_class`` liest ``fees_bps``/``slippage_bps`` nicht. Ohne diese
        Regel würde ein ausdrückliches ``fees_bps=0`` wortlos verworfen. Sie
        liest zugleich Ergebnisse von vor der Einführung der Kostenmodelle
        richtig: die tragen beide Sätze und kein ``cost_model``.
        """
        if (
            isinstance(data, dict)
            and "cost_model" not in data
            and ("fees_bps" in data or "slippage_bps" in data)
        ):
            return {**data, "cost_model": "flat"}
        return data


class TradeMetrics(BaseModel):
    """Gezählt werden **Positionen**, vom ersten Kauf bis zum vollständigen Verkauf.

    Bis 2026-12-22 zählte jeder Teilverkauf als Trade: Buy-and-Hold kam auf
    53.260, und der Profit-Faktor summierte Renditen ohne Gewicht (Befund 9).
    """

    n_trades: int
    win_rate: float
    avg_trade_return: float
    avg_winner: float
    avg_loser: float
    profit_factor: float
    expectancy: float


class BacktestResult(BaseModel):
    """Maschinenlesbares Backtest-Ergebnis. Alles, was die Evaluation braucht."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    strategy_id: str
    data_hash: str
    config: BacktestConfig
    start: date
    end: date
    #: Womit annualisiert wurde (#184). Steht oben statt nur in `config`, weil
    #: die Analytics-Schicht der Webapp es shape-unabhängig lesen muss — Sweep
    #: und Walk-Forward haben andere Ergebnis-Formen, aber denselben Schlüssel.
    periods_per_year: float = 252.0

    # Performance
    total_return: float
    cagr: float
    sharpe: float
    sortino: float
    calmar: float

    # Risiko
    max_drawdown: float
    avg_drawdown: float
    ulcer_index: float

    # Trades
    trades: TradeMetrics

    # Annualisierter Turnover = Σ|gehandeltes Notional| / mittlerer Kontowert
    # pro Jahr (one-way, gleiche Konvention wie quantrace.paper.rebalance).
    # Der Haupttreiber der realisierten Kosten und der Nenner jeder
    # Kapazitätsrechnung. None auf Ergebnissen von vor der Persistierung —
    # die Capacity-Analytik fällt dann auf eine Schätzung aus der Trade-Zahl
    # zurück und weist sie als solche aus.
    turnover_annual: float | None = None

    # Per-regime performance breakdown (written to JSON; computed at backtest time).
    regime_metrics: dict[str, Any] | None = None

    #: Angefordertes gegen tatsächliches Datenfenster (#307). ``None`` auf
    #: Ergebnissen von vor der Einführung — dort ist unbekannt, ob das Fenster
    #: gehalten hat, und *unbekannt* ist nicht *vollständig*: die Leser
    #: unterscheiden beide Fälle.
    coverage: DataCoverage | None = None

    #: Womit gerechnet wurde — Code, Lake-Stand, Korrekturen, Universum,
    #: Rechner (#342). ``None`` auf Alt-Ergebnissen und auf Läufen in einem
    #: Sweep: dort steht der Stempel einmal oben auf dem Sweep.
    gerechnet_mit: Herkunft | None = None

    #: Kontowert je Tag als ``[{date, value}]``. Nur Einzelläufe tragen ihn
    #: hier; Sweep und Walk-Forward führen ``best_equity`` und ``oos_equity``.
    #: Ohne ihn lässt sich keine Strategie tagesgenau gegen Buy-and-Hold prüfen.
    equity: list[dict[str, Any]] | None = None

    # Rohartefakte (optional, nicht serialisiert in JSON)
    equity_curve: Any | None = Field(default=None, exclude=True)  # pd.Series — lazy
    artifacts_path: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvaluationReport(BaseModel):
    """Bewertung nach Performance / Risiko / Stabilität / Realismus / Generalisierung / Einfachheit."""

    strategy_id: str
    backtest_ids: list[str]

    # Score-Komponenten (0..1, höher = besser)
    score_performance: float
    score_risk: float
    score_stability: float
    score_realism: float
    score_generalization: float
    score_simplicity: float
    score_total: float

    passed_guardrails: bool
    rejection_reasons: list[str] = Field(default_factory=list)
    next_variation_hint: str | None = None
    notes: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class FoldResult(BaseModel):
    """Ergebnis eines Walk-Forward-Folds: Train-Sweep → beste Params → Test-Backtest."""

    fold_index: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    chosen_params: dict[str, Any]
    train_sharpe: float = Field(description="Sharpe auf Train (In-Sample)")
    train_cagr: float = 0.0
    test_sharpe: float = Field(description="Sharpe auf Test (Out-of-Sample)")
    test_cagr: float = 0.0
    test_max_drawdown: float = 0.0
    test_n_trades: int = 0
    # Annualisierter Turnover des OOS-Fensters (one-way). None auf alten
    # Ergebnissen und wenn die Order-Records nicht auswertbar waren.
    test_turnover_annual: float | None = None
    # Multiple-testing-Statistik des OOS-Fensters (H0: true SR ≤ 0, Mertens-SE
    # mit den echten Return-Momenten des Test-Fensters; q-Wert via
    # Benjamini-Hochberg über alle Folds). None auf alten Ergebnissen.
    test_n_obs: int | None = None
    test_p_value: float | None = None
    test_q_value: float | None = None
    fdr_significant: bool | None = None


class WalkForwardResult(BaseModel):
    """Aggregiertes Ergebnis einer Walk-Forward-Validation über mehrere Folds."""

    strategy_id: str
    #: Siehe BacktestResult.periods_per_year (#184).
    periods_per_year: float = 252.0
    #: **Tatsächlich gerechnete** Folds (== ``len(folds)``). Degenerierte Folds
    #: — zu kurzes Train — werden übersprungen, sonst validierte man gegen ein
    #: Ein-Bar-Fenster.
    n_folds: int
    #: **Erwartbare** Folds — nicht die angeforderten. Steht neben
    #: ``n_folds``, statt es zu ersetzen: Webapp und Tests lesen dort die
    #: gerechnete Zahl, und eine still geänderte Bedeutung wäre schlimmer als
    #: eine fehlende Angabe.
    #:
    #: **Warum „erwartbar" und nicht „angefordert".** ``split_walk_forward``
    #: beginnt den ersten Fold bei Index 0 — davor liegt kein Train, also
    #: entfällt er **immer**, unabhängig vom Embargo. Wer ``n_folds=4``
    #: anfordert, kann höchstens 3 bekommen. Die angeforderte Zahl hier
    #: abzulegen hiesse, bei jedem Lauf eine Differenz zu melden, die keine
    #: ist — und ein Signal, das immer angeht, ist keins.
    #:
    #: **Warum es die Angabe überhaupt braucht** (#320): dass darüber hinaus
    #: Folds verschwinden dürfen, ist richtig. Dass es niemandem auffällt, ist
    #: es nicht — eine Validierung über zwei statt sechs Folds ist eine andere
    #: Aussage, nicht dieselbe mit weniger Zeilen. Gehen die Zahlen
    #: auseinander, war meist das Embargo zu gross.
    #: ``None`` auf Alt-Ergebnissen.
    n_folds_expected: int | None = None
    rank_by: str = "sharpe"
    folds: list[FoldResult] = Field(default_factory=list)

    #: Bars zwischen Train-Ende und OOS-Start.
    #:
    #: **Warum die Zahl ins Ergebnis gehört** (#320): sie bestimmt, wieviel
    #: von jedem Fold überhaupt übrig bleibt, und ein zu grosses Embargo
    #: lässt Folds verschwinden — leise, weil das Überspringen erlaubt ist.
    #: Wer später fragt „warum sind es zwei Folds statt sechs", findet die
    #: Antwort hier statt im Log von damals. ``None`` auf Alt-Ergebnissen.
    embargo: int | None = None
    #: Woher das Embargo kam:
    #:
    #: ``deklariert``
    #:     Aus ``StrategySpec.lookback_keys``, und es wurde auch ein Wert
    #:     gefunden. Nur dann.
    #: ``kein_lookback``
    #:     Ausdrücklich als „blickt nicht zurück" deklariert (leeres Tupel) —
    #:     ``buy_and_hold``. Embargo 0 ist hier die Antwort, nicht ihr Fehlen.
    #: ``geraten``
    #:     Der Rückfall: grösste ganze Zahl im ``param_space``. **Auch dann,
    #:     wenn eine Deklaration existiert, aber nichts hergab** — ein
    #:     Tippfehler im Schlüssel darf nicht als „belegt" durchgehen.
    #: ``vorgegeben``
    #:     Der Aufrufer hat die Zahl gesetzt.
    #:
    #: Der Unterschied ist der Punkt der Angabe: ein geratenes Embargo kann
    #: um Grössenordnungen danebenliegen, und das darf nicht so aussehen wie
    #: eine belegte Zahl. ``Literal`` und nicht ``str``, damit ein Tippfehler
    #: hier auffällt statt still jede Gleichheitsprüfung scheitern zu lassen.
    embargo_source: (
        Literal["deklariert", "kein_lookback", "geraten", "vorgegeben"] | None
    ) = None

    #: Die Annahmen, unter denen ALLE Folds gerechnet wurden — allen voran die
    #: Kosten. Sweeps persistieren sie längst (``runs[].result.config``); hier
    #: fehlten sie, und weil der Evaluation-Agent fehlende Kosten als *null*
    #: las, bekam jeder Walk-Forward ``realism 0.00``. Der disziplinierte Pfad
    #: wurde damit gegenüber einem Grid systematisch schlechter bewertet, aus
    #: einem Grund, der nichts mit der Strategie zu tun hat.
    #: ``None`` auf Alt-Ergebnissen — dort ist die Annahme unbekannt, nicht null.
    config: BacktestConfig | None = None

    #: Angefordertes gegen tatsächliches Datenfenster über **alle** Folds
    #: (#307). Die Folds selbst sind per Konstruktion vollständig — sie
    #: schneiden das, was da war. Ob das, was da war, dem entsprach, was
    #: angefordert wurde, steht nur hier.
    coverage: DataCoverage | None = None
    #: Womit gerechnet wurde (#342). Siehe ``BacktestResult.gerechnet_mit``.
    gerechnet_mit: Herkunft | None = None

    # Aggregierte Metriken
    is_sharpe_mean: float = Field(0.0, description="Durchschnitt Sharpe In-Sample")
    oos_sharpe_mean: float = Field(0.0, description="Durchschnitt Sharpe Out-of-Sample")
    degradation: float = Field(
        0.0,
        description="OOS/IS-Ratio. 1.0 = perfekt, <0.5 = Overfitting-Warnung",
    )

    # Benjamini-Hochberg-Zusammenfassung über die OOS-Folds (method, alpha,
    # n_tests, n_significant, all_significant). None auf alten Ergebnissen.
    fdr: dict[str, Any] | None = None

    # Inferenz über den *gestitchten* OOS-Pfad (alle Test-Fenster chronologisch
    # konkateniert): annualisierter Sharpe + Stationary-Bootstrap-KI/p-Wert.
    # Die Fold-Mittelung oben gewichtet jeden Fold gleich; der gestitchte Pfad
    # ist die Rendite-Reihe, die ein Live-Deployment tatsächlich erlebt hätte.
    # None auf alten Ergebnissen oder wenn die Test-Fenster zu kurz sind.
    oos_inference: dict[str, Any] | None = None

    # Der gestitchte OOS-Equity-Pfad selbst ([{date, value}], kettennormiert
    # über die Fold-Grenzen). Persistiert, damit Downstream-Analysen (Portfolio-
    # Uniqueness, Factor-Attribution, Bootstrap) auf dem Pfad rechnen können,
    # den ein Deployment erlebt hätte — WF-Ergebnisse hatten bisher gar keinen
    # Return-Pfad im JSON. None auf alten Ergebnissen.
    oos_equity: list[dict[str, Any]] | None = None

    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class KnowledgeNote(BaseModel):
    """Ein Obsidian-Note-Vertrag. Frontmatter + Body, kein freies Markdown-Chaos."""

    folder: Literal[
        "00 Dashboard",
        "01 Hypothesen",
        "02 Strategien",
        "03 Backtests",
        "04 Evaluations",
        "05 Approved Candidates",
        "06 Rejected Ideas",
        "07 Regime Notes",
        "08 Decision Memos",
        "11 Live Monitoring",
        "12 News",
    ]
    title: str
    frontmatter: dict[str, Any]
    body: str
    tags: list[str] = Field(default_factory=list)

    #: Research oder Maschinentest (ADR-013 / vault_layout). Default ist
    #: `smoke`: ein Lauf, der nichts sagt, ist ein Testlauf. Research muss
    #: ausgesprochen werden — die umgekehrte Voreinstellung hat den Vault in
    #: den Zustand gebracht, den der Schnitt vom 2026-08-09 aufgeräumt hat.
    purpose: Purpose = DEFAULT_PURPOSE

    @property
    def path(self) -> str:
        return note_path(self.folder, self.title, self.purpose)

    def to_markdown(self) -> str:
        import yaml

        fm = dict(self.frontmatter)
        if self.tags:
            fm["tags"] = self.tags
        # Der Ordner trägt die Wahrheit, das Feld macht sie lesbar: wer eine
        # einzelne Note vor sich hat (in Obsidian, in einem Diff, in einem
        # LLM-Kontext), sieht ohne den Pfad nicht, aus welcher Spur sie stammt.
        fm["purpose"] = self.purpose
        front = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
        return f"---\n{front}\n---\n\n{self.body.strip()}\n"
