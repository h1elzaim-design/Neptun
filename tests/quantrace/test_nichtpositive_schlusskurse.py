"""Ein Schluss <= 0 macht eine Lücke oder ein Ende, keinen Ausschluss.

**Der Fall.** `LLFLQ` und `SPWRQ` — Chapter-11-Kürzel, Endung „Q" — notieren
nach der Insolvenz bei 0,0001 $; ein Tick darunter liefert EODHD als
`close 0,0000`. Bis zum 2026-12-21 warf das Qualitätstor das **ganze** Papier
aus dem Lauf, samt der Jahre, in denen es Mitglied war. Ausgeschlossen wurden
damit genau die Verlierer: ein Survivorship-Fehler durch die Hintertür.

Geprüft wird hier, dass die Zeilen wegfallen, dass das Symbol im Lauf bleibt,
und dass `_close_untradable` daraus das Richtige macht: am Ende der Reihe ein
Delisting zum letzten positiven Schluss (mit Abschlag), in der Mitte eine
Lücke ohne Verkauf.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantrace.backtest_runner import _close_untradable
from quantrace.data_agent import _unbrauchbare_symbole
from quantrace.quality import check_universe, nichtpositive_schlusskurse_als_luecke

from .test_capital_model import _signals


def _rahmen(closes: list[float]) -> pd.DataFrame:
    idx = pd.bdate_range("2024-12-02", periods=len(closes))
    c = np.asarray(closes, dtype=float)
    return pd.DataFrame(
        {"open": c, "high": c, "low": c, "close": c, "volume": np.full(len(c), 1e4)},
        index=idx,
    )


def _breit(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Wie `data_agent`: Einzelrahmen nebeneinander, Close-Ebene herausgelöst."""
    combined = pd.concat(frames, axis=1)
    combined.columns.names = ["symbol", "field"]
    return combined.xs("close", level="field", axis=1)


def test_am_ende_endet_die_reihe_beim_letzten_positiven_schluss():
    f = _rahmen([0.0003, 0.0002, 0.0002, 0.0, 0.0])
    aus = nichtpositive_schlusskurse_als_luecke({"LLFLQ": f})["LLFLQ"]

    assert len(aus) == 3
    assert aus.index[-1] == f.index[2]
    assert aus["close"].iloc[-1] == pytest.approx(0.0002)


def test_in_der_mitte_wird_es_eine_luecke():
    f = _rahmen([0.0005, 0.0, 0.0004, 0.0003])
    aus = nichtpositive_schlusskurse_als_luecke({"SPWRQ": f})["SPWRQ"]

    assert list(aus.index) == [f.index[0], f.index[2], f.index[3]]
    assert (aus["close"] > 0).all()


def test_ein_sauberer_rahmen_bleibt_derselbe():
    f = _rahmen([10.0, 11.0, 12.0])
    assert nichtpositive_schlusskurse_als_luecke({"SPY": f})["SPY"] is f


def test_das_symbol_bleibt_im_lauf():
    """Vorher: `nonpositive_price` als error → verworfen. Jetzt nichts davon."""
    roh = {"LLFLQ": _rahmen([1.0, 0.5, 0.0]), "SPWRQ": _rahmen([1.0, 0.0, 0.9])}
    assert set(_unbrauchbare_symbole(check_universe(roh))) == {"LLFLQ", "SPWRQ"}

    bereinigt = nichtpositive_schlusskurse_als_luecke(roh)
    assert _unbrauchbare_symbole(check_universe(bereinigt)) == {}


def test_der_backtest_schliesst_am_ende_als_delisting():
    """Das Ende ist ein Delisting: Zwangsverkauf mit Abschlag auf den letzten
    positiven Schluss — nicht zum Kurs null und nicht durchgehalten."""
    frames = {
        "A": _rahmen([10.0] * 8),
        "Q": _rahmen([2.0, 2.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]),
    }
    close = _breit(nichtpositive_schlusskurse_als_luecke(frames))
    entries = _signals(close.index, ["A", "Q"], {"A": [1], "Q": [1]})
    exits = _signals(close.index, ["A", "Q"], {})

    c, _, x = _close_untradable(close, entries, exits, delisting_return=-0.30)

    assert bool(x["Q"].iloc[4]), "Exit auf dem ersten Bar ohne positiven Kurs"
    assert c["Q"].iloc[4] == pytest.approx(0.35), "0,50 minus 30 %"
    assert (c["Q"] > 0).all(), "kein Preis null, an dem vectorbt abbräche"


def test_der_backtest_haelt_ueber_die_luecke_durch():
    frames = {
        "A": _rahmen([10.0] * 6),
        "Q": _rahmen([2.0, 2.0, 0.0, 2.1, 2.2, 2.3]),
    }
    close = _breit(nichtpositive_schlusskurse_als_luecke(frames))
    entries = _signals(close.index, ["A", "Q"], {"A": [1], "Q": [1]})
    exits = _signals(close.index, ["A", "Q"], {})

    c, _, x = _close_untradable(close, entries, exits, delisting_return=-0.30)

    assert not x["Q"].any(), "kein Zwangs-Exit auf einer Lücke"
    assert c["Q"].iloc[2] == pytest.approx(2.0), "fortgeschrieben, ohne Abschlag"


def test_der_loader_bereinigt_vor_dem_qualitaetstor():
    """Die Verdrahtung: `_load_via_bulk` läuft in keinem Test (braucht Schicht 2).

    Stünde der Aufruf hinter `check_universe` oder fiele er weg, wären die
    Q-Kürzel wieder verworfen — und kein anderer Test merkte es.
    """
    import ast
    from pathlib import Path

    quelle = Path(__file__).resolve().parents[2] / "quantrace" / "data_agent.py"
    baum = ast.parse(quelle.read_text())
    funktion = next(
        k for k in ast.walk(baum) if isinstance(k, ast.FunctionDef) and k.name == "_load_via_bulk"
    )
    zeilen = {
        k.func.attr: k.lineno
        for k in ast.walk(funktion)
        if isinstance(k, ast.Call) and isinstance(k.func, ast.Attribute)
    }
    assert "nichtpositive_schlusskurse_als_luecke" in zeilen, "Aufruf fehlt im Loader"
    assert zeilen["nichtpositive_schlusskurse_als_luecke"] < zeilen["check_universe"]
