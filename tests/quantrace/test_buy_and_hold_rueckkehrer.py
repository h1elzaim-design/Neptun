"""Buy-and-Hold hält ein Papier auch nach dessen Rückkehr ins Universum.

Der Fehler von vor dem 2026-12-22: ein Entry je Papier, am ersten Kurs. Fiel es
bei einer Rekonstitution heraus, verkaufte der Runner, und bei der Rückkehr gab
es kein zweites Signal. In `us_top500_liquid_v3` fehlten so 37,5 % aller
Mitglied-Tage (docs/ENTSCHEIDUNGSPRUEFUNG.md, Befund 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantrace.backtest_runner import run_inline
from quantrace.models import BacktestConfig, MarketData, Timeframe
from strategies.templates.buy_and_hold import BuyAndHold

IDX = pd.bdate_range("2021-01-04", periods=60)


def _md(kurse: dict[str, np.ndarray], mitglied: pd.DataFrame | None = None) -> MarketData:
    teile = {}
    for sym, werte in kurse.items():
        s = pd.Series(werte, index=IDX, dtype=float)
        if mitglied is not None:
            s = s.where(mitglied[sym])
        teile[sym] = pd.DataFrame(
            {"open": s, "high": s, "low": s, "close": s, "volume": s.where(s.isna(), 1e6)}
        )
    frame = pd.concat(teile, axis=1)
    frame.columns.names = ["symbol", "field"]
    return MarketData(
        universe="t",
        symbols=list(kurse),
        timeframe=Timeframe.DAILY,
        start=IDX[0].date(),
        end=IDX[-1].date(),
        provider="synthetic",
        frame=frame,
        tradable=mitglied,
    )


def _lauf(md: MarketData):
    cfg = BacktestConfig(fees_bps=0.0, slippage_bps=0.0, execution_lag=0, size=1.0)
    return run_inline("buy_and_hold", BuyAndHold(), md, cfg)


def test_rueckkehrer_wird_wieder_gekauft():
    # A fällt an Bar 20 heraus und kehrt an Bar 30 zurück. Danach steigt nur A.
    a = np.full(60, 100.0)
    a[40:] = 200.0
    mitglied = pd.DataFrame(True, index=IDX, columns=["A", "B"])
    mitglied.iloc[20:30, 0] = False
    res = _lauf(_md({"A": a, "B": np.full(60, 100.0)}, mitglied))
    # Halb A, halb B: A verdoppelt sich, das Konto gewinnt die Hälfte. Mit dem
    # alten Einzelsignal blieb es bei null, weil A nach Bar 30 fehlte.
    assert res.total_return == pytest.approx(0.5, abs=1e-6)


def test_ohne_wechsel_bleibt_es_bei_einem_kauf():
    """Das Dauersignal darf nicht umschichten: die Gewichte sollen driften."""
    res = _lauf(_md({"A": np.linspace(100, 300, 60), "B": np.full(60, 100.0)}))
    assert res.total_return == pytest.approx(1.0, abs=1e-6)
    assert res.trades.n_trades <= 2


def test_eine_kursluecke_loest_keinen_handel_aus():
    a = np.linspace(100, 300, 60)
    ohne = _lauf(_md({"A": a, "B": np.full(60, 100.0)}))
    a = a.copy()
    a[25] = np.nan
    mit = _lauf(_md({"A": a, "B": np.full(60, 100.0)}))
    assert mit.total_return == pytest.approx(ohne.total_return, abs=1e-9)
