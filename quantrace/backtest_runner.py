"""Backtest-Runner auf vectorbt. Konsistente Kosten- und Slippage-Annahmen.

Der Runner kennt keine Strategielogik — er bekommt MarketData + Strategy +
BacktestConfig und liefert ein BacktestResult. Dadurch sind alle Strategien
unter identischen Bedingungen vergleichbar.

Kapitalmodell (ADR-003):
- ``capital_model="shared"`` (Default): EIN Konto über alle Symbole. Das
  Kapital wird gleichgewichtet über die gerade aktiven Positionen verteilt
  (k aktive → je size/k des Kontowerts), umgeschichtet nur bei Signalwechsel,
  dazwischen driften die Gewichte. k=0 → 100% Cash.
- ``capital_model="independent"``: Rollback — jede Spalte ist ihr eigenes
  Konto mit vollem init_cash, Equity = Mittelwert der Sleeves. Keine
  Kapazitäts-Restriktion; nur für Vergleiche mit Alt-Ergebnissen.
"""

from __future__ import annotations

import gc
import logging
from collections.abc import Mapping
from contextlib import contextmanager
from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from quantrace.data_agent import close_prices
from quantrace.models import (
    BacktestConfig,
    BacktestResult,
    MarketData,
    StrategySpec,
    TradeMetrics,
)
from quantrace.stats.capacity import turnover_from_orders
from quantrace.strategy import Strategy, load_strategy

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)

#: Finite stand-in for an infinite profit factor (zero losing trades).
_PROFIT_FACTOR_CAP = 1e6


def run_backtest(
    spec: StrategySpec,
    data: MarketData,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Führt den Backtest aus und gibt das vollständige Ergebnis zurück."""
    config = config or BacktestConfig()
    strategy = load_strategy(spec)
    return _execute(strategy, spec.strategy_id, data, config)


def run_inline(
    strategy_id: str,
    strategy: Strategy,
    data: MarketData,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Variante ohne StrategySpec — bequem für Notebook-Forschung."""
    return _execute(strategy, strategy_id, data, config or BacktestConfig())


def _resolve_annualization(config: BacktestConfig, data: MarketData) -> float:
    """Perioden pro Jahr für diesen Lauf — aus den Daten, nicht aus dem Default.

    `BacktestConfig.annualization` bleibt als **Override** bestehen: wer sie
    explizit setzt, meint sie auch (Tests, Sonderfälle). Wer sie nicht anfasst,
    bekommt den Kalender des Universums.

    Warum die Unterscheidung über `model_fields_set` und nicht über einen
    ``None``-Default: der Feld-Default 252 ist seit jeher öffentlich, und ein
    Wechsel auf ``None`` würde jeden Aufrufer treffen, der ihn liest. So bleibt
    das Feld, was es war, und bekommt nur eine ehrlichere Herkunft (#184).
    """
    if "annualization" in config.model_fields_set:
        return float(config.annualization)
    return float(data.periods_per_year)


def _execute(
    strategy: Strategy,
    strategy_id: str,
    data: MarketData,
    config: BacktestConfig,
) -> BacktestResult:
    try:
        import vectorbt as vbt
    except ImportError as e:
        raise ImportError("vectorbt nicht installiert. `pip install vectorbt`.") from e

    # **Ohne vectorbts Instanz-Cache, und mit Aufräumen am Ende.** Gemessen am
    # 2026-12-21 (400 Papiere × 6.709 Bars, je Kursfeld 20 MiB): ein Backtest
    # hielt bis zu seinem Ende rund 13 Felder dieser Grösse, und **nach** dem
    # Ende immer noch 12. Zwei Ursachen, beide ohne Einfluss auf das Ergebnis:
    #
    # * ``cached_method`` legt jedes Zwischenergebnis (``assets``,
    #   ``asset_value``, ``cash`` …) im Portfolio ab, und zwar in einem Zyklus
    #   (Closure → Instanz → ``__dict__`` → Closure). Abgeräumt wird das erst vom
    #   zyklischen GC — und der zählt Objekte, keine Bytes. In einem Sweep
    #   stapelten sich so die Reste mehrerer Kombinationen übereinander.
    # * Signale, Masken und Gewichte lebten als Locals bis zum Return, obwohl
    #   das Portfolio sie nach dem Bau nicht mehr braucht.
    #
    # Bei 2.054 Papieren ist ein Feld 105 MiB gross — dort ist das der
    # Unterschied zwischen einem und zwei parallelen Workern in 8 GiB.
    with _ohne_vbt_cache(vbt):
        result = _execute_inner(vbt, strategy, strategy_id, data, config)
    gc.collect()
    return result


@contextmanager
def _ohne_vbt_cache(vbt):
    """vectorbts Methoden-Cache für die Dauer eines Backtests ausschalten.

    Der Cache memoisiert nur — die Zahlen sind mit und ohne identisch (getestet
    in ``tests/test_sweep_speicher.py``). Wir rufen ``value()`` genau einmal auf;
    gespart hätte er nichts, gekostet hat er jedes Zwischenergebnis bis zum GC.
    """
    caching = vbt.settings["caching"]
    vorher = caching["enabled"]
    caching["enabled"] = False
    try:
        yield
    finally:
        caching["enabled"] = vorher


def _execute_inner(
    vbt,
    strategy: Strategy,
    strategy_id: str,
    data: MarketData,
    config: BacktestConfig,
) -> BacktestResult:
    close = close_prices(data)
    entries, exits = strategy.generate_signals(data)
    entries, exits = _lag_signals(entries, exits, config.execution_lag)
    im_handel = _im_handel(data, close)
    if im_handel is not None:
        entries = _einstieg_beim_beitritt(entries, exits, close.notna() & im_handel)
    # NACH dem Lag: der Zwangs-Exit ist keine Strategie-Entscheidung, die
    # verzögert gehandelt würde, sondern eine Ausführungsschranke.
    close, entries, exits = _close_untradable(
        close,
        entries,
        exits,
        im_handel,
        delisting_return=config.delisting_return,
        je_symbol=getattr(data, "delisting_returns", None),
    )
    if data.handel_ab is not None:
        ab = pd.Timestamp(data.handel_ab)
        close, entries, exits = close.loc[ab:], entries.loc[ab:], exits.loc[ab:]
        if close.empty:
            raise ValueError(f"Ab {data.handel_ab} gibt es keinen Handelstag im Datensatz.")

    fees, slippage, config = _cost_inputs(close, config, data)

    multi_asset = isinstance(close, pd.DataFrame) and close.shape[1] > 1
    if config.capital_model == "shared" and multi_asset:
        pf = _shared_portfolio(vbt, close, entries, exits, fees, slippage, config)
    else:
        # Einzel-Symbol (shared == independent per Konstruktion) oder explizites
        # capital_model="independent"-Rollback: jede Spalte ist ihr eigenes Konto
        # mit vollem init_cash; die Equity wird unten per Mittelwert aggregiert.
        # cash_sharing=False macht diese Semantik EXPLIZIT — der alte Aufruf
        # (cash_sharing=True ohne group_by) war vectorbt-versionsabhängig und
        # teilte auf neueren Versionen das Kapital in Spaltenreihenfolge zu
        # (erstes Symbol ~95%, Rest Krümel). Siehe ADR-003.
        pf = vbt.Portfolio.from_signals(
            close=close,
            entries=entries,
            exits=exits,
            init_cash=config.cash,
            fees=fees,
            slippage=slippage,
            size=config.size,
            size_type=config.size_type,
            freq=config.freq,
            cash_sharing=False,
        )
    # Das Portfolio hält, was es braucht. Alles andere geht jetzt, nicht erst
    # mit dem Return — siehe `_execute`.
    start, end = _to_date(close.index[0]), _to_date(close.index[-1])
    del entries, exits, fees, slippage, close

    annualization = _resolve_annualization(config, data)

    equity = _aggregate_equity(pf, config.cash)
    metrics = _compute_metrics(equity, annualization)
    trades = _trade_metrics(pf)
    turnover = _turnover_annual(pf, equity, annualization)
    del pf

    return BacktestResult(
        strategy_id=strategy_id,
        data_hash=data.content_hash,
        config=config.model_copy(update={
            "calendar": data.calendar,
            "annualization": int(annualization),
            "delisting_returns": dict(data.delisting_returns),
            "risk_free_note": "Sharpe gegen 0, Cash unverzinst",
        }),
        periods_per_year=annualization,
        start=start,
        end=end,
        # `start`/`end` oben sind längst die tatsächlichen Grenzen — was fehlte,
        # war das **angeforderte** Fenster daneben. Ohne beides nebeneinander
        # kann ein Leser den Unterschied nicht bemerken (#307).
        coverage=data.coverage,
        total_return=metrics["total_return"],
        cagr=metrics["cagr"],
        sharpe=metrics["sharpe"],
        sortino=metrics["sortino"],
        calmar=metrics["calmar"],
        max_drawdown=metrics["max_drawdown"],
        avg_drawdown=metrics["avg_drawdown"],
        ulcer_index=metrics["ulcer_index"],
        trades=trades,
        turnover_annual=turnover,
        equity_curve=equity,
    )


def _cost_inputs(
    close: pd.DataFrame | pd.Series,
    config: BacktestConfig,
    data: MarketData | None = None,
):
    """Fees/Slippage für vectorbt — skalar (flat) oder pro Spalte (per Klasse).

    ``cost_model="flat"`` reproduziert das bisherige Verhalten exakt: ein
    Skalar für alle Symbole. ``"per_asset_class"`` löst die Profile aus
    `config/costs.yaml` auf (bzw. nutzt vorbelegte ``config.symbol_costs`` als
    explizites Override) und baut per-Spalte-Arrays; die effektive Slippage
    pro Seite ist ``slippage_bps + spread_bps/2``. Die aufgelöste Tabelle wird
    an die zurückgegebene Config gehängt, damit das persistierte Ergebnis
    seine Kosten-Annahmen dokumentiert.

    ``data.cost_class`` — gesetzt von konstruierten Universen — dient als
    Rückfall für Symbole ohne eigenen Eintrag. Ohne ihn bekäme ein
    Regel-Universum aus hunderten Small Caps die Kosten von SPY.
    """
    if config.cost_model != "per_asset_class":
        return config.fees_bps / 10_000.0, config.slippage_bps / 10_000.0, config

    symbols = list(close.columns) if isinstance(close, pd.DataFrame) else [close.name or "?"]

    table = config.symbol_costs
    if table is None:
        from quantrace.costs import resolve_symbol_costs

        table = resolve_symbol_costs(
            [str(s) for s in symbols],
            fallback_class=data.cost_class if data is not None else None,
        )
    else:
        missing = [s for s in symbols if str(s) not in table]
        if missing:
            raise ValueError(
                f"cost_model=per_asset_class: symbol_costs vorbelegt, aber ohne {missing}"
            )

    fees = np.array([table[str(s)].fees_bps for s in symbols], dtype=float) / 10_000.0
    slippage = (
        np.array([table[str(s)].effective_slippage_bps for s in symbols], dtype=float)
        / 10_000.0
    )

    # **Der Spread skaliert mit dem Kursniveau** (#323). Die Klassenzahl steht
    # pro Symbol und gilt für den ganzen Backtest — richtig, solange das Papier
    # auf normalem Niveau handelt. Fällt es auf zwei Zehntelcent, stimmt sie um
    # Grössenordnungen nicht mehr: eine Bewegung von 0,0002 auf 0,0003 ist
    # +50 % und dabei genau ein Tick.
    #
    # Gemessen am 2026-09-05: 0,5–0,7 % der Kurszellen tragen 99,7 % der
    # Rendite, durchweg insolvente Papiere kurz vor dem Delisting.
    # `buy_and_hold` kam über 2007–2012 auf CAGR +2.333 % bei 99 % Drawdown —
    # beides zusammen gibt es nicht.
    #
    # Deshalb wird die Slippage hier **pro Zelle** statt pro Spalte: das
    # Maximum aus der Klassenzahl und dem kleinstmöglichen Halbspread an
    # diesem Kurs. Eine Untergrenze, also kann sie Kosten nur erhöhen.
    from quantrace.costs import (
        DEZIMALKURSE_AB,
        HALBSPREAD_VOR_DEZIMAL_BPS,
        spread_untergrenze_bps,
    )

    boden = spread_untergrenze_bps(close.to_numpy()) / 10_000.0
    vor_dezimal = np.asarray(close.index < pd.Timestamp(DEZIMALKURSE_AB))
    if vor_dezimal.any():
        boden[vor_dezimal] = np.maximum(
            boden[vor_dezimal], HALBSPREAD_VOR_DEZIMAL_BPS / 10_000.0
        )
    slippage_je_zelle = np.maximum(np.broadcast_to(slippage, boden.shape), boden)

    if isinstance(close, pd.Series):
        # Einzel-Symbol: Skalar für die Fees, die Slippage bleibt zeitvariabel.
        fees = float(fees[0])
        slippage = pd.Series(slippage_je_zelle, index=close.index)
    else:
        slippage = pd.DataFrame(
            slippage_je_zelle, index=close.index, columns=close.columns
        )

    config = config.model_copy(update={"symbol_costs": dict(table)})
    return fees, slippage, config


def _lag_signals(
    entries: pd.DataFrame,
    exits: pd.DataFrame,
    lag: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Delay execution by `lag` bars to remove same-bar look-ahead.

    A strategy decides on bar *t* using prices observed up to and including
    `close[t]`. You cannot also *trade* at `close[t]` — that price is only
    known once the bar has closed. Shifting the boolean signals forward by one
    bar makes vectorbt fill at `close[t+1]`, so every order uses strictly
    past-or-present information. This is applied at the runner level (not per
    strategy) so the execution model is identical across the whole catalogue.

    `lag <= 0` is a deliberate opt-out for signals already lagged upstream.
    """
    if lag <= 0:
        return entries, exits
    return (
        entries.shift(lag, fill_value=False),
        exits.shift(lag, fill_value=False),
    )


def _im_handel(data: MarketData, close: pd.DataFrame) -> pd.DataFrame | None:
    """Wann ein Papier gehalten werden darf: Mitglied **und** nach dem Vorlauf.

    ``None``, wenn beides nie einschränkt (flaches Universum ohne Vorlauf).
    """
    if data.tradable is None and data.handel_ab is None:
        return None
    if data.tradable is None:
        maske = pd.DataFrame(True, index=close.index, columns=close.columns)
    else:
        maske = (
            data.tradable.reindex(index=close.index, columns=close.columns)
            .fillna(False)
            .astype(bool)
        )
    if data.handel_ab is not None:
        maske &= np.asarray(close.index >= pd.Timestamp(data.handel_ab))[:, None]
    return maske


def _einstieg_beim_beitritt(
    entries: pd.DataFrame, exits: pd.DataFrame, handelbar: pd.DataFrame
) -> pd.DataFrame:
    """Kommt ein Papier dazu, das die Strategie gerade halten will, wird gekauft.

    Die Signale laufen auf der vollen Historie, das Kaufsignal kann also **vor**
    dem Beitritt gelegen haben. Ohne diesen Schritt verfiele es, und die
    Strategie bliebe bis zum nächsten Kreuzen draußen, während Buy-and-Hold vom
    ersten Tag an hält (docs/ENTSCHEIDUNGSPRUEFUNG.md, Befund 5). Der Zustand
    kommt aus den bereits verzögerten Signalen, liest also nichts Neues.
    """
    neu = handelbar & ~handelbar.shift(fill_value=False).astype(bool)
    return entries | (_held_mask(entries, exits) & neu)


def _close_untradable(
    close: pd.DataFrame,
    entries: pd.DataFrame,
    exits: pd.DataFrame,
    tradable: pd.DataFrame | None = None,
    *,
    delisting_return: float = 0.0,
    je_symbol: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """**Was keinen Kurs hat, kann nicht gehalten werden — aber Lücke ≠ Ende.**

    Ohne diese Regel überlebt eine Position das Papier. Nachgemessen an dem
    Fall, für den der Lake gebaut wurde: ein Symbol handelt ab Bar 20 nicht
    mehr, die Strategie hat keinen Exit gefeuert, weil ihre Indikatoren auf
    ``NaN`` laufen und jeder Vergleich damit ``False`` ergibt. ``_held_mask``
    liest nur Signale, ``from_orders`` kann bei ``NaN`` nicht verkaufen.
    Ergebnis ohne Korrektur: 47.500 $ eingefroren zum letzten bekannten Kurs,
    das zweite Papier dauerhaft auf 47,5 % des Buches gedeckelt statt auf 95 %.

    **Zwei Ursachen, die im Rahmen gleich aussehen und es nicht sind:**

    * **Kein Kurs beobachtet.** Handelsaussetzung, fehlende Partition, ein Tag,
      an dem dieses Papier nicht handelte, während andere es taten — im
      Bulk-Lake der Normalfall. Wer hier verkauft, verkauft wegen einer
      Datenlücke. Eine frühere Fassung tat genau das: eine einzelne fehlende
      Bar liquidierte die Position, und die Strategie stieg oft nie wieder ein,
      weil ihr Entry-Signal ein Crossover war. Die Qualitätsprüfung fängt das
      nicht ab — sie meldet ``NaN`` als *Warnung*, nicht als Fehler.
      **Also: durchhalten und den letzten Kurs fortschreiben.**
    * **Kein Kurs mehr, nie wieder.** Delisting, Insolvenz. Der Lauf endet für
      dieses Papier. **Also: verkaufen** — aber nicht zum letzten beobachteten
      Schluss. Der ist der Kurs, zu dem zuletzt *jemand* gehandelt hat, nicht
      der Erlös: CRSP-Delisting-Renditen liegen bei performance-bedingten
      Streichungen im Mittel um -30 % darunter (#318). ``delisting_return``
      ist dieser Abschlag, ``je_symbol`` überschreibt ihn dort, wo der Grund
      bekannt ist — eine Fusion zahlt aus, eine Insolvenz nicht.

    Unterschieden wird an genau einem Merkmal: liegt *irgendwann später* noch
    ein Kurs? Das ist Buchhaltung über ein abgeschlossenes Ereignis, keine
    Handelsentscheidung — die Strategie hat den Zeitpunkt nicht gewählt.

    ``tradable`` ist die dritte Ursache und kommt nicht aus den Kursen, sondern
    aus dem Universum: ein Papier scheidet bei der Rekonstitution aus (#255).
    Das ist kein Datenproblem und wird deshalb auch nicht aus ``NaN``
    erschlossen, sondern ausdrücklich mitgegeben — sonst wäre ein Ausscheiden
    von einer Handelsaussetzung nicht zu unterscheiden, und je nach Rateweg
    würde entweder durchgehalten (falsch) oder bei jeder Lücke verkauft (auch
    falsch).

    Ein Abgang aus dem Index ist kein Delisting: die Kurse laufen im Rahmen
    weiter, der Verkauf geschieht zum Kurs dieses Tages und ohne Abschlag.
    """
    handelbar = close.notna()
    voll = bool(handelbar.all().all())
    if voll and tradable is None:
        return close, entries, exits

    raus = pd.DataFrame(False, index=close.index, columns=close.columns)
    im_universum = (
        tradable.reindex(index=close.index, columns=close.columns).fillna(False).astype(bool)
        if tradable is not None
        else None
    )

    if not voll:
        # Gibt es an oder nach diesem Bar noch einen Kurs? Rückwärts-cummax
        # über die Handelbarkeit. Nur wo das False ist, endet der Lauf.
        spaeter = handelbar[::-1].cummax()[::-1].astype(bool)
        endgueltig = ~spaeter & handelbar.shift(fill_value=False)
        raus |= endgueltig
        close = close.ffill()
        # Der Abschlag gilt ab dem ersten Bar ohne Kurs — genau dem, auf dem
        # der Zwangsverkauf fillt. Dass er auch danach steht, ist nur
        # Konsistenz: die Position ist zu dem Zeitpunkt weg.
        close = _delisting_abschlag(close, spaeter, delisting_return, je_symbol)

    if im_universum is not None:
        # Ausgeschieden: gestern Mitglied, heute nicht.
        raus |= im_universum.shift(fill_value=False).astype(bool) & ~im_universum
        handelbar &= im_universum

    return close, entries & handelbar, exits | raus


def _delisting_abschlag(
    close: pd.DataFrame | pd.Series,
    spaeter: pd.DataFrame | pd.Series,
    vorgabe: float,
    je_symbol: Mapping[str, float] | None,
) -> pd.DataFrame | pd.Series:
    """Den letzten beobachteten Schluss auf den Erlös herunterziehen (#318).

    ``spaeter`` ist wahr, solange es an oder nach diesem Bar noch einen Kurs
    gibt; ``~spaeter`` markiert damit genau den Schwanz nach dem Verschwinden.
    Auf dessen erstem Bar fillt der Zwangsverkauf.

    ``je_symbol`` schlägt die Vorgabe — dort steht, was der Katalog über den
    *Grund* weiss. Eine Übernahme zahlt den letzten Kurs (0), eine Insolvenz
    nicht. Fehlt der Grund, gilt die vorsichtige Annahme: zu teuer gerechnet
    verwirft eine gute Strategie, zu billig gerechnet gibt eine schlechte frei.
    """
    je_symbol = dict(je_symbol or {})
    if isinstance(close, pd.Series):
        r = float(je_symbol.get(close.name, vorgabe))
        return close if r == 0.0 else close.mask(~spaeter, close * (1.0 + r))
    faktor = pd.Series(
        {c: 1.0 + float(je_symbol.get(c, vorgabe)) for c in close.columns}, dtype=float
    )
    if bool((faktor == 1.0).all()):
        return close
    return close.mask(~spaeter, close.mul(faktor, axis=1))


def _held_mask(entries: pd.DataFrame, exits: pd.DataFrame) -> pd.DataFrame:
    """In-Position-Zustand pro Spalte aus Entry-/Exit-Events (long-only).

    Ein Entry setzt den Zustand auf "held", ein Exit auf "flat"; dazwischen
    wird der letzte Zustand fortgeschrieben (ffill), Start ist flat. Fallen
    Entry und Exit auf denselben Bar, gewinnt der **Exit** — im Zweifel flat
    ist die konservative Auflösung und deterministisch dokumentiert (das
    alte from_signals-Verhalten hing an vectorbt-Defaults).
    """
    sig = np.where(exits.to_numpy(), 0.0, np.where(entries.to_numpy(), 1.0, np.nan))
    state = pd.DataFrame(sig, index=entries.index, columns=entries.columns)
    return state.ffill().fillna(0.0).astype(bool)


def _shared_target_sizes(
    held: pd.DataFrame,
    invested_fraction: float,
    close: pd.DataFrame | None = None,
    band: float = 0.0,
) -> pd.DataFrame:
    """Zielgewichts-Matrix für den Shared-Pfad — NaN heißt "keine Order".

    Auf Bars, an denen sich die Mitgliedschaft ändert (irgendein Symbol kommt
    dazu oder fliegt raus), bekommt jede aktive Position das Ziel
    ``invested_fraction / k`` (k = Anzahl aktiver) und jede gerade
    ausscheidende das Ziel 0 (Vollverkauf). Alle übrigen Zellen sind NaN —
    vectorbt platziert dort keine Order, die Gewichte driften mit dem Markt
    bis zum nächsten Signalwechsel. k=0 heißt: alles verkaufen, 100% Cash.

    Mit ``band > 0`` bleiben bestehende Positionen auch an diesen Bars liegen,
    solange ihr Gewicht höchstens ``band`` (relativ) vom Ziel abweicht, siehe
    ``_ziele_mit_band``.
    """
    if band > 0 and close is not None:
        return _ziele_mit_band(held, invested_fraction, close, band)
    k = held.sum(axis=1)
    weights = (
        held.astype(float).div(k.where(k > 0, other=np.nan), axis=0).fillna(0.0)
        * invested_fraction
    )
    changed = held.ne(held.shift(fill_value=False)).any(axis=1)
    # Orders nur für Spalten, die jetzt aktiv sind (neues 1/k-Ziel) oder gerade
    # aussteigen (Ziel 0) — nie gehaltene Spalten bleiben ohne Order (NaN).
    involved = held | held.shift(fill_value=False)
    order_mask = involved & changed.to_numpy()[:, None]
    return weights.where(order_mask, other=np.nan)


def _ziele_mit_band(
    held: pd.DataFrame, anteil: float, close: pd.DataFrame, band: float
) -> pd.DataFrame:
    """Zielgewichte, bei denen nur geordert wird, was wirklich abweicht.

    Ein- und Ausstiege werden immer gehandelt. Eine bestehende Position nur,
    wenn sie mehr als ``band`` relativ vom Ziel ``anteil / k`` weg ist. Läuft
    die Summe der Gewichte dadurch vom investierten Anteil weg, wird alles neu
    gestellt: nach oben fehlte sonst das Geld für den nächsten Kauf, nach unten
    läge es brach.

    Die Gewichte werden dafür mit den Kursen fortgeschrieben. Kosten gehen nicht
    ein; sie verschieben ein Gewicht um Hundertstel, die Schwelle liegt bei
    einem Fünftel.
    """
    h = held.to_numpy()
    kurs = close.to_numpy(dtype=float)
    ziele = np.full(h.shape, np.nan)
    gewicht = np.zeros(h.shape[1])
    bar = 1.0
    vorher = np.zeros(h.shape[1], dtype=bool)
    toleranz = min(0.05, (1.0 - anteil) / 2)
    for t in range(h.shape[0]):
        if t:
            with np.errstate(divide="ignore", invalid="ignore"):
                r = kurs[t] / kurs[t - 1]
            gewicht *= np.where(np.isfinite(r), r, 1.0)
            wert = gewicht.sum() + bar
            gewicht /= wert
            bar /= wert
        jetzt = h[t]
        if np.array_equal(jetzt, vorher):
            continue
        k = int(jetzt.sum())
        ziel = anteil / k if k else 0.0
        handeln = jetzt != vorher
        if k:
            handeln |= jetzt & (np.abs(gewicht / ziel - 1.0) > band)
            summe = np.where(handeln, np.where(jetzt, ziel, 0.0), gewicht).sum()
            if abs(summe - anteil) > toleranz:
                handeln = jetzt | vorher
        neu = np.where(jetzt, ziel, 0.0)
        ziele[t, handeln] = neu[handeln]
        gewicht = np.where(handeln, neu, gewicht)
        bar = 1.0 - gewicht.sum()
        vorher = jetzt
    return pd.DataFrame(ziele, index=held.index, columns=held.columns)


def _shared_portfolio(
    vbt,
    close: pd.DataFrame,
    entries: pd.DataFrame,
    exits: pd.DataFrame,
    fees,
    slippage,
    config: BacktestConfig,
):
    """EIN Konto über alle Symbole: Equal-Weight über die aktiven Positionen.

    ``group_by=True + cash_sharing=True`` bündelt alle Spalten in eine Gruppe
    mit einem Cash-Pool; ``size_type="targetpercent"`` ordert auf das Ziel
    "x% des Kontowerts" (nicht des freien Cashs — die Zuteilung ist dadurch
    unabhängig von der Spaltenreihenfolge); ``call_seq="auto"`` führt
    Verkäufe vor Käufen aus, damit Umschichtungen aus dem freigewordenen
    Cash finanziert werden. Verifiziert gegen vectorbt 1.1.0.
    """
    held = _held_mask(entries, exits)
    size = _shared_target_sizes(held, config.size, close, config.rebalance_band)
    return vbt.Portfolio.from_orders(
        close=close,
        size=size,
        size_type="targetpercent",
        group_by=True,
        cash_sharing=True,
        call_seq="auto",
        init_cash=config.cash,
        fees=fees,
        slippage=slippage,
        freq=config.freq,
    )


def equity_points(equity: pd.Series) -> list[dict[str, object]]:
    """Kontowert je Tag in der Form, die alle Ergebnis-JSONs teilen."""
    return [
        {"date": ts.date().isoformat(), "value": float(v)}
        for ts, v in zip(equity.index, np.asarray(equity, dtype=float), strict=True)
        if np.isfinite(v)
    ]


def _aggregate_equity(pf, init_cash: float) -> pd.Series:
    val = pf.value()
    if isinstance(val, pd.DataFrame):
        # Nur noch im independent-Rollback erreichbar: jede Spalte ist ein
        # eigenes Konto mit vollem init_cash, der Mittelwert ist die
        # gleichgewichtete Sleeve-Aggregation (dokumentierte Alt-Semantik).
        # Der Shared-Pfad liefert bereits eine einzelne Konto-Serie.
        val = val.mean(axis=1)
    return val.astype(float)


def _compute_metrics(equity: pd.Series, ann: float) -> dict[str, float]:
    ret = equity.pct_change().dropna()
    if ret.empty or equity.iloc[0] == 0:
        return dict.fromkeys(
            [
                "total_return",
                "cagr",
                "sharpe",
                "sortino",
                "calmar",
                "max_drawdown",
                "avg_drawdown",
                "ulcer_index",
            ],
            0.0,
        )

    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1)

    # Sample std (ddof=1) — academic Sharpe/Sortino definition and consistent
    # with quantrace.stats.sharpe. ddof=0 would understate vol and inflate the
    # ratios. std of a single observation is NaN, which the `> 0` guard catches.
    std = ret.std(ddof=1)
    sharpe = float(np.sqrt(ann) * ret.mean() / std) if std > 0 else 0.0

    # Abweichung nach unten **von null**, über alle Tage. Die Streuung der
    # Verlusttage um ihr eigenes Mittel wäre null, wenn jeder Verlust gleich
    # groß ist, egal wie groß (docs/ENTSCHEIDUNGSPRUEFUNG.md, Befund 6).
    downside = float(np.sqrt((ret.clip(upper=0.0) ** 2).mean()))
    sortino = float(np.sqrt(ann) * ret.mean() / downside) if downside > 0 else 0.0

    running_max = equity.cummax()
    dd = equity / running_max - 1
    max_dd = float(dd.min())
    avg_dd = float(dd[dd < 0].mean()) if (dd < 0).any() else 0.0
    ulcer = float(np.sqrt((dd**2).mean()))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    metrics = {
        "total_return": total_return,
        "cagr": cagr,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown": max_dd,
        "avg_drawdown": avg_dd,
        "ulcer_index": ulcer,
    }
    # Never let NaN/inf leak into results — they break JSON serialisation and
    # silently corrupt sweep ranking (NaN comparisons are always False).
    return {k: (v if np.isfinite(v) else 0.0) for k, v in metrics.items()}


def _order_notionals(orders: pd.DataFrame) -> list[float]:
    """|Größe × Preis| je Order aus vectorbts ``records_readable``.

    Die Spaltennamen sind versionsabhängig kapitalisiert ("Size"/"size"),
    deshalb wird case-insensitiv aufgelöst. Fehlt eine der beiden Spalten,
    gibt es keinen Turnover — dann lieber gar keine Zahl als eine falsche.
    """
    if orders is None or orders.empty:
        return []
    lookup = {str(c).strip().lower(): c for c in orders.columns}
    size_col, price_col = lookup.get("size"), lookup.get("price")
    if size_col is None or price_col is None:
        return []
    notional = (
        orders[size_col].astype(float).abs() * orders[price_col].astype(float).abs()
    )
    return [float(x) for x in notional.to_numpy() if np.isfinite(x)]


def _turnover_annual(pf, equity: pd.Series, annualization: float) -> float | None:
    """Annualisierter Turnover aus den Order-Records; None wenn nicht ableitbar.

    Der Haupttreiber der realisierten Kosten — und ohne ihn ist jede
    Kapazitätsaussage geraten. Bewusst weich verdrahtet: Order-Records sind
    vectorbt-versionsabhängig, und ein fehlender Turnover darf niemals einen
    sonst gültigen Backtest scheitern lassen (die Analytik fällt dann auf die
    ausgewiesene Schätzung zurück).
    """
    try:
        orders = pf.orders.records_readable
    except Exception:  # pragma: no cover — vectorbt versionsabhängig
        return None

    notionals = _order_notionals(orders)
    if not notionals or equity.empty:
        return None

    try:
        profile = turnover_from_orders(
            notionals, equity.to_numpy(dtype=float), periods_per_year=float(annualization)
        )
    except ValueError:  # degeneriertes Konto (NAV ≤ 0) — keine sinnvolle Zahl
        return None
    return profile.annual_turnover


def _trade_metrics(pf) -> TradeMetrics:
    try:
        # Positionen, nicht `pf.trades`: dort ist jeder Teilverkauf ein Trade.
        trades = pf.positions.records_readable
    except Exception:  # pragma: no cover — vectorbt versionsabhängig
        trades = pd.DataFrame()

    if trades.empty or "Return" not in trades.columns:
        return TradeMetrics(
            n_trades=0,
            win_rate=0.0,
            avg_trade_return=0.0,
            avg_winner=0.0,
            avg_loser=0.0,
            profit_factor=0.0,
            expectancy=0.0,
        )

    rets = trades["Return"].astype(float)
    winners = rets[rets > 0]
    losers = rets[rets < 0]
    # In Geld, nicht als Summe von Renditen: 50 % auf eine kleine Position
    # wiegen sonst so viel wie 50 % auf eine große.
    pnl = trades["PnL"].astype(float)
    gross_win = pnl[pnl > 0].sum()
    gross_loss = -pnl[pnl < 0].sum()
    # Cap at a large finite value instead of inf: a strategy with zero losing
    # trades would otherwise serialise to invalid JSON (`Infinity`) and poison
    # any downstream ranking or averaging.
    if gross_loss > 0:
        profit_factor = min(float(gross_win / gross_loss), _PROFIT_FACTOR_CAP)
    elif gross_win > 0:
        profit_factor = _PROFIT_FACTOR_CAP
    else:
        profit_factor = 0.0

    return TradeMetrics(
        n_trades=int(len(rets)),
        win_rate=float(len(winners) / len(rets)),
        avg_trade_return=float(rets.mean()),
        avg_winner=float(winners.mean()) if not winners.empty else 0.0,
        avg_loser=float(losers.mean()) if not losers.empty else 0.0,
        profit_factor=profit_factor,
        expectancy=float(rets.mean()),
    )


def _to_date(ts) -> date:
    return pd.Timestamp(ts).date()
