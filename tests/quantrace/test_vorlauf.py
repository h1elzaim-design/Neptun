"""Vorlauf, Umschicht-Schwelle und die übrigen Regeln von 2026-12-22.

docs/ENTSCHEIDUNGSPRUEFUNG.md, Befunde 4, 5, 6, 7, 9, 10 und 13.
"""

from __future__ import annotations

import importlib
import pkgutil
from datetime import date

import numpy as np
import pandas as pd
import pytest

import strategies.templates as vorlagen
from quantrace import backtest_runner as br
from quantrace.data_agent import endet_in_notlage, equal_weight_benchmark, gewertete_kurse
from quantrace.models import BacktestConfig, MarketData, Timeframe
from quantrace.strategy import Strategy
from quantrace.walk_forward import _slice_market_data
from strategies.templates.buy_and_hold import BuyAndHold
from strategies.templates.momentum_12_1 import CrossSectionalMomentum

OHNE_KOSTEN = {"cost_model": "flat", "fees_bps": 0.0, "slippage_bps": 0.0}


def _md(close: pd.DataFrame, tradable: pd.DataFrame | None = None, **extra) -> MarketData:
    felder = {
        (s, f): close[s] * k
        for s in close
        for f, k in (("open", 1.0), ("high", 1.01), ("low", 0.99), ("close", 1.0), ("volume", 1e4))
    }
    frame = pd.DataFrame(felder)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns, names=["symbol", "field"])
    return MarketData(
        universe="t", symbols=list(close), timeframe=Timeframe.DAILY, provider="test",
        start=close.index[0].date(), end=close.index[-1].date(), frame=frame,
        tradable=tradable, **extra,
    )


def _kurse(n: int = 900, k: int = 6, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0004, 0.015, (n, k))
    return pd.DataFrame(
        100 * np.exp(r.cumsum(axis=0)),
        index=pd.bdate_range("2015-01-01", periods=n), columns=list("ABCDEFGH")[:k],
    )


def _alle_vorlagen() -> list[type[Strategy]]:
    aus = []
    for m in pkgutil.iter_modules(vorlagen.__path__):
        modul = importlib.import_module(f"strategies.templates.{m.name}")
        aus += [
            c for c in vars(modul).values()
            if isinstance(c, type) and issubclass(c, Strategy) and c.__module__ == modul.__name__
        ]
    return aus


# --- Befund 5: keine Zukunft über den Rückblick -------------------------------


@pytest.mark.parametrize("klasse", _alle_vorlagen(), ids=lambda c: c.__name__)
def test_ein_spaeteres_mitglied_beeinflusst_die_anderen_nicht(klasse):
    """Dass F einmal ins Universum kommt, darf vorher niemand merken."""
    close = _kurse()
    beitritt = 850
    tradable = pd.DataFrame(True, index=close.index, columns=close.columns)
    tradable.iloc[:beitritt, 5] = False
    anders = close.copy()
    anders.iloc[:, 5] = close.iloc[:, 5] * np.exp(np.linspace(0, 6, len(close)))

    andere = list(close.columns[:5])
    a = klasse().generate_signals(_md(close, tradable))
    b = klasse().generate_signals(_md(anders, tradable))
    for x, y in zip(a, b, strict=True):
        pd.testing.assert_frame_equal(x[andere].iloc[:beitritt], y[andere].iloc[:beitritt])


@pytest.mark.parametrize("klasse", _alle_vorlagen(), ids=lambda c: c.__name__)
def test_spaetere_kurse_aendern_fruehere_signale_nicht(klasse):
    close = _kurse()
    ganz = klasse().generate_signals(_md(close))
    kurz = klasse().generate_signals(_md(close.iloc[:850]))
    for x, y in zip(ganz, kurz, strict=True):
        pd.testing.assert_frame_equal(x.iloc[:850], y)


def test_ein_neues_mitglied_wird_sofort_gehalten_wenn_das_signal_steht():
    """Das Kaufsignal lag vor dem Beitritt. Früher verfiel es."""
    close = _kurse(n=400, k=3)
    close["C"] = np.linspace(50, 200, 400)
    tradable = pd.DataFrame(True, index=close.index, columns=close.columns)
    tradable.iloc[:300, 2] = False
    md = _md(close, tradable)
    entries, exits = br._lag_signals(
        *CrossSectionalMomentum(top_quantile=0.3).generate_signals(
            md.model_copy(update={"tradable": None})
        ), 1,
    )
    im = br._im_handel(md, close)
    mit = br._einstieg_beim_beitritt(entries, exits, im)
    assert not entries["C"].iloc[300]
    assert mit["C"].iloc[300]
    assert not (mit & ~entries)["C"].iloc[:300].any()


def test_vorlauf_wird_weder_gehandelt_noch_gewertet():
    close = _kurse(n=600, k=3)
    ab = close.index[300]
    res = br.run_inline("x", BuyAndHold(), _md(close, handel_ab=ab.date()), BacktestConfig(**OHNE_KOSTEN))
    assert res.start == ab.date()
    assert res.equity_curve.index[0] == ab
    # Kaufen und Halten ist ab dem ersten Tag investiert, nicht erst ab dem zweiten.
    erwartet = 0.05 + 0.95 * (close.iloc[-1] / close.loc[ab]).mean()
    assert res.total_return + 1 == pytest.approx(erwartet)
    assert res.coverage.actual_start == ab.date()


def test_ohne_vorlauf_und_ohne_schwelle_rechnet_ein_flaches_universum_wie_bisher():
    close = _kurse(n=300, k=4)
    held = close > close.rolling(20).mean()
    pd.testing.assert_frame_equal(
        br._shared_target_sizes(held, 0.95), br._shared_target_sizes(held, 0.95, close, 0.0)
    )
    assert br._im_handel(_md(close), close) is None


def test_fold_rechnet_ab_dem_ersten_tag_mit_fertigen_indikatoren():
    close = _kurse(n=1000)
    start, ende = close.index[600], close.index[700]
    fold = _slice_market_data(_md(close), start, ende)
    res = br.run_inline("m", CrossSectionalMomentum(), fold, BacktestConfig(**OHNE_KOSTEN))
    assert res.start == start.date()
    assert res.equity_curve.iloc[1] != res.equity_curve.iloc[0], "am ersten Tag schon investiert"
    assert len(res.equity_curve) == 101


def test_marktmittel_nur_aus_mitgliedern():
    close = _kurse(n=100, k=3)
    tradable = pd.DataFrame(True, index=close.index, columns=close.columns)
    tradable.iloc[:, 2] = False
    md = _md(close, tradable, handel_ab=close.index[10].date())
    kurse = gewertete_kurse(md)
    assert kurse["C"].isna().all() and len(kurse) == 90
    pd.testing.assert_series_equal(
        equal_weight_benchmark(kurse), equal_weight_benchmark(close[["A", "B"]].iloc[10:])
    )


# --- Befund 7: Umschichten ----------------------------------------------------


def _auftraege(z: pd.DataFrame) -> int:
    return int(z.notna().to_numpy().sum())


def test_kleine_abweichungen_bleiben_liegen_ein_und_ausstiege_nicht():
    idx = pd.bdate_range("2020-01-01", periods=10)
    spalten = [f"S{i}" for i in range(60)]
    close = pd.DataFrame(100.0, index=idx, columns=spalten)
    close.loc[idx[3]:, "S0"] = 105.0  # 5 % vom Ziel weg
    close.loc[idx[3]:, "S1"] = 160.0  # 60 % vom Ziel weg
    held = pd.DataFrame(True, index=idx, columns=spalten)
    held.loc[: idx[4], "S59"] = False
    z = br._shared_target_sizes(held, 0.95, close, 0.20)
    assert z.iloc[5].notna().sum() == 2, "nur der Neue und der Ausreißer"
    assert z.loc[idx[5], "S59"] == pytest.approx(0.95 / 60)
    assert z.loc[idx[5], "S1"] == pytest.approx(0.95 / 60)
    assert np.isnan(z.loc[idx[5], "S0"])


def test_ausstieg_wird_immer_verkauft_und_brachliegendes_geld_neu_verteilt():
    idx = pd.bdate_range("2020-01-01", periods=6)
    close = pd.DataFrame(100.0, index=idx, columns=list("ABCDEFGHIJ"))
    held = pd.DataFrame(True, index=idx, columns=close.columns)
    held.loc[idx[3]:, "A"] = False
    z = br._shared_target_sizes(held, 0.95, close, 0.20)
    assert z.loc[idx[3], "A"] == 0.0
    # 9,5 % frei: mehr als die Toleranz, also alle auf 95/9.
    assert z.loc[idx[3], "B"] == pytest.approx(0.95 / 9)


def test_schwelle_spart_auftraege_und_laesst_das_konto_investiert():
    close = _kurse(n=500, k=8, seed=5)
    held = (close > close.rolling(15).mean())
    alt, neu = (br._shared_target_sizes(held, 0.95, close, b) for b in (0.0, 0.20))
    assert _auftraege(neu) < _auftraege(alt)
    # Wer ein- oder aussteigt, steht in beiden.
    wechsel = held.ne(held.shift(fill_value=False))
    assert neu.where(wechsel).equals(alt.where(wechsel))


# --- Befunde 4, 6, 9, 10, 13 --------------------------------------------------


def test_notlage_oder_uebernahme():
    ruhig = pd.Series(np.r_[np.linspace(60, 90, 100), np.full(20, 98.0)])
    assert not endet_in_notlage(ruhig)
    assert endet_in_notlage(pd.Series(np.r_[np.full(100, 60.0), 40.0]))
    langsam = pd.Series(np.linspace(100, 45, 130))
    assert endet_in_notlage(langsam)
    assert endet_in_notlage(pd.Series([10.0] * 5)), "zu wenig bekannt heißt vorsichtig"


def test_sortino_misst_verluste_an_null():
    """Lauter gleich große Verluste: die alte Formel hatte Streuung null."""
    r = np.tile([0.02, -0.01], 100)
    eq = pd.Series(np.r_[1.0, np.cumprod(1 + r)], index=pd.bdate_range("2020-01-01", periods=201))
    m = br._compute_metrics(eq, 252)
    assert m["sortino"] == pytest.approx(np.sqrt(252) * 0.005 / np.sqrt(0.5 * 0.01**2))


def test_eine_position_ist_ein_trade_auch_mit_teilverkaeufen():
    close = _kurse(n=300, k=5)
    res = br.run_inline(
        "bh", BuyAndHold(), _md(close), BacktestConfig(rebalance_band=0.0, **OHNE_KOSTEN)
    )
    assert res.trades.n_trades == 5


def test_vor_den_centkursen_kostet_der_handel_mindestens_zehn_basispunkte():
    idx = pd.DatetimeIndex(["2001-04-06", "2001-04-09"])
    close = pd.DataFrame({"SPY": [100.0, 100.0], "QQQ": [100.0, 100.0]}, index=idx)
    _, slip, _ = br._cost_inputs(close, BacktestConfig(), _md(close))
    assert slip.iloc[0].min() >= 10.0 / 1e4
    assert slip.iloc[1].max() < 10.0 / 1e4


def test_der_datenhash_sieht_die_mitte():
    close = _kurse(n=300, k=2)
    anders = close.copy()
    anders.iloc[100:200, 0] /= 4
    assert _md(close).content_hash == _md(close.copy()).content_hash
    assert _md(close).content_hash != _md(anders).content_hash


def test_lesebeginn_bleibt_im_lake_und_unter_der_grenze(monkeypatch):
    from quantrace import bulk_read
    from quantrace.data_agent import _lesebeginn

    monkeypatch.setattr(bulk_read, "_actions_window", lambda p: (date(2000, 1, 3), date(2026, 9, 4)))
    monkeypatch.delenv("QUANTRACE_LAKE_START", raising=False)
    monkeypatch.setenv("QUANTRACE_MAX_ADJUST_WINDOW_DAYS", "0")
    assert _lesebeginn(date(2022, 1, 1), date(2026, 1, 1), 731) == date(2020, 1, 1)
    assert _lesebeginn(date(2000, 6, 1), date(2026, 1, 1), 731) == date(2000, 1, 3), (
        "davor gibt es keine Splits, und der Lader bräche ab"
    )
    assert _lesebeginn(date(2000, 1, 3), date(2026, 1, 1), 731) == date(2000, 1, 3)
    monkeypatch.setenv("QUANTRACE_MAX_ADJUST_WINDOW_DAYS", "3000")
    assert _lesebeginn(date(2015, 1, 1), date(2022, 12, 31), 731) >= date(2014, 10, 1)
    assert _lesebeginn(date(2010, 1, 1), date(2022, 12, 31), 731) == date(2010, 1, 1)
