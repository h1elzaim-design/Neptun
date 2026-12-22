"""Strategie gegen Messlatte: Ausrichtung und die Antworten bei bekanntem Können."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantrace.stats.benchmark import aligned_returns, compare_to_benchmark, series_from_points
from quantrace.stats.sharpe import deflated_sharpe_from_summary

T = 2500
IDX = pd.bdate_range("2015-01-01", periods=T)


def _kurve(r: np.ndarray) -> pd.Series:
    return pd.Series(100.0 * np.cumprod(1.0 + r), index=IDX[: len(r)])


@pytest.fixture(scope="module")
def markt() -> np.ndarray:
    return np.random.default_rng(1).normal(0.0004, 0.01, T)


def test_der_markt_selbst_hat_keinen_vorsprung(markt):
    c = compare_to_benchmark(_kurve(markt), _kurve(markt))
    assert c.sharpe_diff == 0.0
    assert (c.diff_ci_low, c.diff_ci_high) == (0.0, 0.0)
    assert c.beta == pytest.approx(1.0)
    assert c.alpha_annual == pytest.approx(0.0, abs=1e-9)
    assert c.psr_vs_benchmark == pytest.approx(0.5)


def test_mehr_beta_ist_kein_koennen(markt):
    c = compare_to_benchmark(_kurve(1.5 * markt), _kurve(markt))
    assert c.beta == pytest.approx(1.5, rel=1e-6)
    assert c.sharpe_diff == pytest.approx(0.0, abs=1e-6)


def test_echter_vorsprung_wird_erkannt(markt):
    eigen = np.random.default_rng(2).normal(0.0006, 0.004, T)
    c = compare_to_benchmark(_kurve(0.5 * markt + eigen), _kurve(markt))
    assert c.diff_ci_low > 0
    assert c.alpha_t_stat > 3
    assert c.psr_vs_benchmark > 0.95


def test_gepaartes_intervall_ist_enger_als_der_sharpe_selbst(markt):
    """Wer fast im Gleichschritt läuft, lässt sich viel genauer vergleichen."""
    eng = compare_to_benchmark(
        _kurve(markt + np.random.default_rng(3).normal(0, 0.001, T)), _kurve(markt)
    )
    # Ein Sharpe über zehn Jahre ist auf rund ±0,63 genau.
    assert eng.diff_ci_high - eng.diff_ci_low < 0.4


def test_blockweise_gezogen_ist_reproduzierbar(markt):
    a = compare_to_benchmark(_kurve(1.1 * markt + 1e-4), _kurve(markt), n_resamples=250)
    b = compare_to_benchmark(_kurve(1.1 * markt + 1e-4), _kurve(markt), n_resamples=250)
    assert a == b


def test_luecke_im_walk_forward_zaehlt_nicht_mit(markt):
    """Zwischen zwei Testabschnitten steht die Kurve still, der Markt nicht."""
    ganz = _kurve(markt)
    teil1, teil2 = ganz.iloc[:1000], ganz.iloc[1100:]
    # Kettennormiert wie `walk_forward.oos_equity`.
    gestitcht = pd.concat([teil1, teil2 / teil2.iloc[0] * teil1.iloc[-1]])
    df = aligned_returns(gestitcht, ganz)
    assert IDX[1100] not in df.index
    assert len(df) == 999 + (T - 1100 - 1)
    np.testing.assert_allclose(df["strategy"], df["benchmark"])


def test_zu_wenig_gemeinsame_tage(markt):
    with pytest.raises(ValueError, match="gemeinsame Tage"):
        compare_to_benchmark(_kurve(markt).iloc[:100], _kurve(markt))


def test_punkte_aus_dem_json():
    s = series_from_points([{"date": "2020-01-02", "value": 1}, {"date": "2020-01-03", "value": 2}])
    assert s.loc["2020-01-03"] == 2.0


def test_dsr_gegen_den_bollinger_befund():
    """Befund 3: 0,963 gegen null, 0,447 gegen den Sharpe von Buy-and-Hold."""
    rt = np.sqrt(252)
    # Streuung so, dass der erwartete Bestwert der gespeicherte ist (0,0782).
    basis = np.linspace(-1, 1, 9)

    def dsr(skala: float, gegen: float):
        return deflated_sharpe_from_summary(
            observed_sharpe_period=0.42146559 / rt,
            trial_sharpes_period=list(basis * skala / rt),
            n_obs=6708,
            skew=0.7117483,
            kurt=17.49507,
            benchmark_sharpe_period=gegen / rt,
        )

    eins = dsr(1.0, 0.0).expected_max_sharpe_period * rt
    skala = 0.078167115 / eins
    assert dsr(skala, 0.0).dsr == pytest.approx(0.963, abs=0.002)
    assert dsr(skala, 0.369).dsr == pytest.approx(0.447, abs=0.005)
