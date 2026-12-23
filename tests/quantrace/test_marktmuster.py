"""Ein Muster zählt nur, wenn es in beiden Hälften steht und nicht nach Zufall aussieht."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantrace import marktmuster as mm

IDX = pd.bdate_range("2005-01-03", periods=3000)


def _welt(zusatz=None, seed: int = 5):
    """Markt mit wechselnder Schwankung; ``zusatz(unruhig)`` ist der Eigenanteil je Tag."""
    rng = np.random.default_rng(seed)
    unruhig = (np.arange(len(IDX)) // 150) % 2 == 1
    m = rng.normal(0.0003, np.where(unruhig, 0.02, 0.006))
    eigen = rng.normal(0, 0.004, len(IDX)) + (0 if zusatz is None else zusatz(unruhig))
    markt = pd.Series(100 * np.cumprod(1 + m), index=IDX)
    konto = pd.Series(100 * np.cumprod(1 + 0.8 * m + eigen), index=IDX)
    return markt, konto, pd.Series(eigen, index=IDX)


def _befund(name, *welt):
    return next(x for x in mm.muster(*welt) if x.id == name)


def test_ein_echter_zusammenhang_haelt():
    x = _befund("markt_unruhig", *_welt(lambda u: np.where(u, -0.0015, 0.0005)))
    assert x.befund == "haelt"
    assert x.erste_haelfte < 0 and x.zweite_haelfte < 0 and x.t < -mm.T_GRENZE


def test_was_in_der_zweiten_haelfte_dreht_ist_kein_muster():
    vorne = np.arange(len(IDX)) < 1500
    x = _befund("markt_unruhig", *_welt(lambda u: np.where(u, np.where(vorne, -0.002, 0.002), 0)))
    assert x.befund == "kippt"


def test_eine_haelfte_nahe_null_bestaetigt_nichts():
    """Vorne stark, hinten nur zufällig dasselbe Vorzeichen: das trägt nicht."""
    vorne = np.arange(len(IDX)) < 1500
    x = _befund("markt_unruhig", *_welt(lambda u: np.where(u & vorne, -0.004, 0)))
    assert abs(x.t) > mm.T_GRENZE
    assert x.befund != "haelt"


def test_reiner_zufall_haelt_fast_nie():
    """Vier Fragen an 25 zufällige Verläufe: höchstens eine Handvoll darf durchkommen."""
    treffer = sum(x.befund == "haelt" for s in range(25) for x in mm.muster(*_welt(seed=s)))
    assert treffer <= 5


def test_kein_blick_nach_vorn():
    """Der Umstand eines Tages ändert sich nicht, wenn sich dieser Tag und alles danach ändert."""
    markt, konto, _ = _welt()
    vorher = mm._umstaende(markt, konto).iloc[:2000]
    markt2, konto2 = markt.copy(), konto.copy()
    markt2.iloc[1999:] *= 0.3
    konto2.iloc[1999:] *= 0.3
    pd.testing.assert_frame_equal(vorher, mm._umstaende(markt2, konto2).iloc[:2000])


def test_zu_wenig_tage_ist_kein_befund():
    markt, konto, eigen = (x.iloc[:300] for x in _welt())
    assert {x.befund for x in mm.muster(markt, konto, eigen)} <= {"zu_wenig_tage"}


def test_beta_kommt_aus_den_tagen_davor():
    rng = np.random.default_rng(1)
    m = rng.normal(0, 0.01, 600)
    r = np.where(np.arange(600) < 300, 0.5, 1.5) * m
    b = mm.rollendes_beta(r, m)
    assert b[0] == pytest.approx(0.5)
    assert b[300] == pytest.approx(0.5)
    assert b[300 + mm.BETA_TAGE] == pytest.approx(1.5)
    assert np.isnan(mm.rollendes_beta(r, np.zeros(600))).all()
