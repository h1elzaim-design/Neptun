"""Die Beiträge je Aktie müssen sich zur Kontorendite aufaddieren, sonst sind sie erfunden."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantrace import einbruch, herkunft
from quantrace.backtest_runner import run_backtest
from quantrace.models import BacktestConfig, MarketData, Timeframe
from quantrace.strategy_registry import build_spec
from quantrace.walk_forward import _slice_market_data, walk_forward
from tests.quantrace.erfunden import erfundener_markt


@pytest.fixture(scope="module")
def markt() -> MarketData:
    return erfundener_markt()


def _spec(strategie: str = "sma_crossover", **params):
    return build_spec(strategie, "erfunden", Timeframe.DAILY, params or {"fast": 10, "slow": 40})[1]


def _tagesgewinne(v: einbruch.Verlauf) -> np.ndarray:
    summe = np.zeros(len(v.tage))
    for zeilen, _, gewinn, _ in v.bloecke():
        summe[zeilen] += gewinn.sum(axis=1)
    return summe


@pytest.mark.parametrize("modell", ["shared", "independent"])
@pytest.mark.parametrize("strategie", ["sma_crossover", "buy_and_hold"])
def test_beitraege_und_kosten_ergeben_jeden_tag_die_kontorendite(markt, modell, strategie):
    params = {"fast": 10, "slow": 40} if strategie == "sma_crossover" else {}
    spec = build_spec(strategie, "erfunden", Timeframe.DAILY, params)[1]
    cfg = BacktestConfig(capital_model=modell)
    v = einbruch.Verlauf([einbruch.rechne_abschnitt(spec, markt, cfg)])
    rendite = np.diff(v.konto) / v.konto[:-1]
    erklaert = (_tagesgewinne(v) - v.kosten())[1:] / v.konto[:-1]
    np.testing.assert_allclose(erklaert, rendite, atol=1e-12)
    assert v.kosten().sum() > 0
    assert (v.kosten() > -1e-12).all()


def test_das_konto_ist_das_der_engine(markt):
    ergebnis = run_backtest(_spec(), markt, BacktestConfig())
    a = einbruch.rechne_abschnitt(_spec(), markt, BacktestConfig())
    np.testing.assert_array_equal(a.konto, ergebnis.equity_curve.to_numpy())
    assert einbruch.abweichung(ergebnis.equity_curve.to_numpy(), a.konto) == 0.0


def test_ein_einbruch_wird_ohne_rest_verteilt(markt):
    v = einbruch.Verlauf([einbruch.rechne_abschnitt(_spec(), markt, BacktestConfig())])
    z = einbruch.zusammenfassen(v)
    assert z["einbrueche"], "der erfundene Markt bricht ein"
    for e in z["einbrueche"]:
        summe = (
            np.sum([a["pfad"] for a in e["aktien"]], axis=0) + e["uebrige"]["pfad"] + np.array(e["kosten"])
        )
        assert summe[0] == pytest.approx(0, abs=1e-9)
        assert summe[-1] == pytest.approx(e["tiefe"], abs=1e-3)
        assert len(e["schritte"]) == len(summe) <= einbruch.SCHRITTE
        assert e["n_verlierer"] <= e["n_gehalten"]
        assert 1 <= e["haelfte_durch"] <= e["n_verlierer"]
        assert all(k <= 0 for k in e["kosten"])


def test_walk_forward_trifft_den_gespeicherten_verlauf(markt):
    spec = _spec()
    wf = walk_forward(
        spec.model_copy(update={"param_space": {"fast": [5, 10], "slow": [40]}}), markt, n_folds=3,
        max_workers=1,
    )
    abschnitte = [
        einbruch.rechne_abschnitt(
            spec.model_copy(update={"params": {**spec.params, **f.chosen_params}}),
            _slice_market_data(markt, pd.Timestamp(f.test_start), pd.Timestamp(f.test_end)),
            BacktestConfig(),
        )
        for f in wf.folds
    ]
    v = einbruch.Verlauf(abschnitte)
    assert len(wf.folds) >= 2
    assert [p["date"] for p in wf.oos_equity] == [t.date().isoformat() for t in v.tage]
    assert einbruch.abweichung([p["value"] for p in wf.oos_equity], v.konto) < 1e-12
    rendite = np.diff(v.konto) / v.konto[:-1]
    np.testing.assert_allclose((_tagesgewinne(v) - v.kosten())[1:] / v.konto[:-1], rendite, atol=1e-12)
    # Auch ein Einbruch über die Naht hinweg geht auf.
    naht = len(abschnitte[0].tage)
    e = einbruch.Einbruch(naht - 40, naht + 40, None, float(v.konto[naht + 40] / v.konto[naht - 40] - 1))
    pfad = einbruch.beitraege(v, [e])[0][0]
    kosten = v.kosten()[naht - 39 : naht + 41].sum() / v.konto[naht - 40]
    assert pfad[-1].sum() - kosten == pytest.approx(e.tiefe, abs=1e-12)


def test_bis_schneidet_den_pruefzeitraum_ab(markt):
    v = einbruch.Verlauf([einbruch.rechne_abschnitt(_spec(), markt, BacktestConfig())])
    z = einbruch.zusammenfassen(v, bis="2012-06-30")
    assert z["bis"] == "2012-06-29"
    assert len(z["konto"]) < len(v.konto)
    assert all(e["tief"] <= z["bis"] for e in z["einbrueche"])


def test_ein_zweiter_absturz_vor_der_erholung_zaehlt_eigen():
    konto = [100, 60, 90, 70, 95, 110, 104, 112]
    e = einbruch.einbrueche(konto, mindestens=0.05)
    assert [(x.beginn, x.tief, x.erholt) for x in e] == [(0, 1, 5), (2, 3, 4), (5, 6, 7)]
    assert e[0].tiefe == pytest.approx(-0.4)


@pytest.mark.parametrize("konto", [[], [1.0], [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]])
def test_ohne_rueckgang_kein_einbruch(konto):
    assert einbruch.einbrueche(konto) == []


def test_offener_einbruch_hat_keine_erholung():
    assert einbruch.einbrueche([100, 120, 90, 95])[0].erholt is None


def test_abweichung_erkennt_anderen_verlauf_und_andere_laenge():
    assert einbruch.abweichung([1, 2, 3], [10, 20, 30]) == pytest.approx(0)
    assert einbruch.abweichung([1, 2, 3], [1, 2, 3.3]) > einbruch.TOLERANZ
    assert einbruch.abweichung([1, 2, 3], [1, 2]) is None


def test_steht_nicht_im_code_stempel():
    """Eine neue Zerlegung darf kein altes Ergebnis zu „anderer Code" machen."""
    dateien = herkunft.rechnende_dateien()
    assert "quantrace/einbruch.py" not in dateien
    assert "quantrace/marktmuster.py" not in dateien
