"""Kurssprünge, die nie stattgefunden haben (`quantrace/kursspruenge.py`).

Die Zahlen sind die echten Zeilen aus dem Lake, gemessen am 2026-12-22.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from quantrace import befunde
from quantrace.bulk_read import _apply_actions
from quantrace.kursspruenge import fremde_zeilen


def reihe(code, start, close, adjusted=None, volume=None):
    tage = [d.date() for d in pd.bdate_range(start, periods=len(close))]
    return pd.DataFrame(
        {
            "instrument": f"code.{code}.US.s1", "code": code, "date": tage,
            "open": close, "high": close, "low": close, "close": close,
            "volume": volume or [1e6] * len(close), "adjusted_close": adjusted or close,
        }
    )


def splits(*zeilen):
    return pd.DataFrame(zeilen, columns=["code", "date", "split"])


def renditen(frame, s=None):
    aus, verworfen = _apply_actions(frame, s if s is not None else pd.DataFrame(), pd.DataFrame())
    assert not verworfen
    return aus["close"].pct_change().dropna().to_numpy()


def test_split_der_im_kurs_schon_steckt_wird_nicht_noch_einmal_gerechnet():
    f = reihe("PIXR", "2005-04-14", [47.855, 47.195, 46.465, 46.31, 45.5, 47.44])
    r = renditen(f, splits(("PIXR", date(2005, 4, 19), "2.000000/1.000000")))
    assert np.abs(r).max() < 0.05


def test_echter_split_bleibt():
    f = reihe("NVDA", "2020-01-06", [100.0, 101, 50.0, 51], [50.0, 50.5, 50, 51])
    r = renditen(f, splits(("NVDA", date(2020, 1, 8), "2/1")))
    assert r == pytest.approx([0.01, -0.0099, 0.02], abs=1e-3)


def test_split_neben_seinem_tag_wandert_dorthin():
    """Kurs halbiert sich zwei Tage vor dem Eintrag. Nur weglassen ließe −50 % stehen."""
    f = reihe("AAA", "2020-01-06", [100.0, 101, 50.0, 51, 51.5, 52])
    r = renditen(f, splits(("AAA", date(2020, 1, 10), "2/1")))
    assert np.abs(r).max() < 0.03


def test_echter_absturz_mit_zusammenlegung_bleibt():
    """1:10 zusammengelegt und am selben Tag 40 % verloren."""
    f = reihe("BBB", "2020-01-06", [1.0, 1.0, 6.0, 6.0], [10.0, 10, 6, 6])
    r = renditen(f, splits(("BBB", date(2020, 1, 8), "1/10")))
    assert r[1] == pytest.approx(-0.4)


def test_fehlende_aktion_nimmt_die_rendite_des_anbieters():
    close = [9.3369, 10.2325, 9.9943, 22.3399, 21.33, 22.2801, 22.5899]
    adjusted = [10.5495, 11.5614, 11.2923, 12.0243, 11.4807, 11.992, 12.1589]
    r = renditen(reihe("HON", "2002-10-10", close, adjusted))
    assert r == pytest.approx(np.diff(adjusted) / adjusted[:-1], abs=1e-3)


def test_lange_zeit_auf_doppelter_stueckzahl_behaelt_ihre_kurse():
    """FTI 2004-03-01 bis 2006-11-09, hier auf 30 Tage gekürzt."""
    close = [25.65, 26.30] + [53.56 + i * 0.1 for i in range(30)] + [59.5 / 2, 58.74 / 2]
    adjusted = [c * 0.1586 for c in close[:2]] + [c * 0.0793 for c in close[2:32]] + [
        c * 0.1586 for c in close[32:]
    ]
    aus, _ = _apply_actions(reihe("FTI", "2004-02-26", close, adjusted), pd.DataFrame(), pd.DataFrame())
    assert len(aus) == 34
    assert np.abs(aus["close"].pct_change().dropna()).max() < 0.07


def test_stehende_anbieterspalte_verdeckt_keinen_absturz():
    """Die Spalte steht still, der Kurs fällt weiter: das Verhältnis hält nicht."""
    f = reihe("ENRNQ", "2001-11-26", [4.01, 4.11, 0.61, 0.36, 0.26, 0.40], [4.01, 4.11, 4.11, 4.11, 4.11, 4.11])
    assert renditen(f)[1] == pytest.approx(-0.8516, abs=1e-3)


@pytest.mark.parametrize("close", [[80.0, 82, 30, 29, 31], [40.0, 77, 148, 347, 194, 325, 225, 90]])
def test_echte_bewegungen_bleiben_wie_sie_sind(close):
    """Abstürze und Short Squeezes stehen in beiden Spalten und bleiben."""
    assert renditen(reihe("GME", "2021-01-22", close)) == pytest.approx(np.diff(close) / close[:-1])


def test_ein_paar_stueck_zum_vierfachen_kurs_sind_keine_beobachtung():
    close = np.array([52.0] * 12 + [205.58, 52.27, 52.47])
    volume = np.array([5e6] * 12 + [10.0, 6e6, 7e6])
    assert list(np.flatnonzero(fremde_zeilen(close, volume))) == [12]


def test_stehengebliebener_kurs_ohne_umsatz_faellt_weg():
    close = np.array([298.0] * 12 + [5.12] * 90)
    volume = np.array([4e6] * 12 + [0.0] * 90)
    assert fremde_zeilen(close, volume).sum() == 90


def test_duenne_zeile_zwischen_zwei_niveaus_belegt_keinen_kurs():
    """SGP 2008: 20.000 Stück zu 2,50, davor 25,83, danach 9,10."""
    close = np.array([25.8] * 12 + [2.5] * 5 + [9.1, 9.0])
    volume = np.array([1e7] * 12 + [2e4, 0, 0, 0, 0] + [1e8, 5e7])
    assert list(np.flatnonzero(fremde_zeilen(close, volume))) == [12, 13, 14, 15, 16]


def test_zusammenlegung_mit_kleinerer_stueckzahl_ist_kein_fremder_kurs():
    """Kurs verzehnfacht, Umsatz fällt auf ein Hundertstel, und beides bleibt."""
    close = np.array([1.0] * 20 + [10.0] * 40)
    volume = np.array([1e8] * 20 + [1e6] * 40)
    assert not fremde_zeilen(close, volume).any()


def test_sonderdividende_ist_kein_fehlender_split():
    """KDP 2018-07-10: 103,75 $ Ausschüttung, der Kurs fällt um denselben Betrag."""
    f = reihe("KDP", "2018-07-06", [122.24, 122.05, 20.4, 20.6, 21.0, 21.2], [18.3, 18.3, 20.4, 20.6, 21, 21.2])
    d = pd.DataFrame([("KDP", date(2018, 7, 10), 103.75)], columns=["code", "date", "dividend"])
    aus, _ = _apply_actions(f, pd.DataFrame(), d)
    assert aus["close"].pct_change().iloc[2] == pytest.approx(20.4 / (122.05 - 103.75) - 1)


def test_platzhalter_ist_kein_kurs():
    close = np.array([22.1, 999999.9999, 21.85, 21.9])
    assert list(np.flatnonzero(fremde_zeilen(close, None))) == [1]


def test_eine_zeile_beim_36fachen_und_zurueck():
    close = np.array([362.05, 357.95, 364.79, 13294.7, 360.69, 362.05])
    assert list(np.flatnonzero(fremde_zeilen(close, np.full(6, 2000.0)))) == [3]


def test_taeglich_wechselnde_niveaus_entscheidet_das_register():
    close = np.array([30000.0, 0.67] * 8)
    assert not fremde_zeilen(close, np.full(16, 1000.0)).any()


# --- Register ------------------------------------------------------------------


def _register(tmp_path, monkeypatch, text):
    (tmp_path / "t.yaml").write_text("entscheidungen:\n" + text)
    gelesen = befunde.lade_entscheidungen(tmp_path)
    monkeypatch.setattr("quantrace.bulk_read.lade_entscheidungen", lambda: gelesen)


def test_niveau_macht_die_rendite_des_tages_null(tmp_path, monkeypatch):
    f = reihe("CERN", "2010-12-14", [92.91, 92.49, 94.11, 24.2525, 24.015])
    _register(tmp_path, monkeypatch, "  []")
    assert renditen(f)[2] < -0.7
    _register(tmp_path, monkeypatch, "  - {code: CERN, tag: 2010-12-17, was: niveau, grund: ein Viertel}")
    r = renditen(f)
    assert r[2] == pytest.approx(0.0, abs=1e-9)
    assert r[[0, 1, 3]] == pytest.approx([-0.00452, 0.01752, -0.00979], abs=1e-4)


def test_niveau_geht_dem_split_im_feed_vor(tmp_path, monkeypatch):
    _register(tmp_path, monkeypatch, "  - {code: NBL, tag: 2013-05-29, was: niveau, grund: ein Viertel}")
    f = reihe("NBL", "2013-05-27", [234.76, 236.52, 59.12, 59.1])
    r = renditen(f, splits(("NBL", date(2013, 5, 29), "2/1")))
    assert r[1] == pytest.approx(0.0, abs=1e-9)


def test_entschiedener_split_wandert_nicht_und_zaehlt_nicht_doppelt(tmp_path, monkeypatch):
    f = reihe("AAA", "2020-01-06", [100.0, 101, 50.0, 51, 51.5, 52])
    _register(tmp_path, monkeypatch, "  - {code: AAA, tag: 2020-01-10, was: akzeptieren}")
    r = renditen(f, splits(("AAA", date(2020, 1, 10), "2/1")))
    assert r[1] == pytest.approx(50 / 101 - 1)
    assert r[3] == pytest.approx(2 * 51.5 / 51 - 1)


def test_nach_dem_ende_laeuft_nichts_weiter(tmp_path, monkeypatch):
    """MVL 2009-12-17: Marvel gehört Disney, das Kürzel zeigt danach etwas anderes."""
    f = reihe("MVL", "2009-12-14", [53.68, 54.02, 54.16, 29.6, 30.275, 13.87])
    _register(tmp_path, monkeypatch, "  - {code: MVL, tag: 2009-12-17, was: ende, grund: Disney}")
    aus, _ = _apply_actions(f, pd.DataFrame(), pd.DataFrame())
    assert list(aus["close"]) == [53.68, 54.02, 54.16]


def test_ende_laesst_ein_spaeter_neu_vergebenes_kuerzel_stehen(tmp_path, monkeypatch):
    f = reihe("MVL", "2015-01-05", [10.0, 10.1, 10.2])
    _register(tmp_path, monkeypatch, "  - {code: MVL, tag: 2009-12-17, was: ende, grund: Disney}")
    aus, _ = _apply_actions(f, pd.DataFrame(), pd.DataFrame())
    assert len(aus) == 3


@pytest.mark.parametrize(
    "eintrag",
    [
        "  - {code: A, tag: 2010-12-17, was: niveau}",
        "  - {code: A, tag: 2010-12-17, was: ende}",
        "  - {code: A, von: 2010-12-17, bis: 2010-12-18, art: x, was: niveau, grund: g}",
    ],
)
def test_niveau_braucht_tag_und_grund(tmp_path, monkeypatch, eintrag):
    with pytest.raises(ValueError, match="genau einen Tag"):
        _register(tmp_path, monkeypatch, eintrag)


def test_das_register_im_repo_ist_gueltig():
    e = befunde.lade_entscheidungen()
    assert e["CERN@2010-12-17"].was == "niveau"


# --- Ausschüttungen: im Feed je heutiger Aktie, im Kurs je damaliger -----------------


def ausschuettung(code, tag, betrag):
    return pd.DataFrame([(code, tag, betrag)], columns=["code", "date", "dividend"])


def test_dividende_vor_einer_zusammenlegung_wird_zurueckgerechnet():
    """C zahlte 2008 0,32 $. Der Feed nennt 3,20 $, umgerechnet auf die Aktie von 2011."""
    f = reihe("C", "2008-07-30", [18.75, 18.69, 18.69], adjusted=[162.2, 163.3, 163.3])
    aus, _ = _apply_actions(
        f, splits(("C", date(2011, 5, 9), "1/10")), ausschuettung("C", date(2008, 7, 31), 3.2)
    )
    assert aus["close"].pct_change().iloc[1] == pytest.approx(18.69 / (18.75 - 0.32) - 1)


def test_dividende_vor_einem_split_wird_zurueckgerechnet():
    """AAPL zahlte 2012 2,65 $. Im Feed stehen 0,0946 $ je Aktie von 2020."""
    f = reihe("AAPL", "2012-08-08", [619.86, 620.73, 621.7])
    s = splits(("AAPL", date(2014, 6, 9), "7/1"), ("AAPL", date(2020, 8, 31), "4/1"))
    aus, _ = _apply_actions(f, s, ausschuettung("AAPL", date(2012, 8, 9), 0.0946))
    assert aus["close"].pct_change().iloc[1] == pytest.approx(620.73 / (619.86 - 2.6488) - 1)


def test_schon_damaliger_betrag_bleibt_wenn_der_anbieter_ihn_stuetzt():
    """FLG 2008 bis 2018: der Feed hat diese Zeilen nie umgerechnet."""
    kurve = 1 - 0.25 / 16.65
    f = reihe("FLG", "2008-08-01", [16.65, 16.4, 16.4], adjusted=[16.65 * kurve, 16.4, 16.4])
    s = splits(("FLG", date(2024, 7, 12), "1/3"))
    aus, _ = _apply_actions(f, s, ausschuettung("FLG", date(2008, 8, 4), 0.25))
    assert aus["close"].pct_change().iloc[1] == pytest.approx(16.4 / 16.4 - 1, abs=1e-9)


def test_ausschuettung_am_tag_der_zusammenlegung():
    """EXPE 2011-12-21: 1:2 und 15,125 $ (TripAdvisor) am selben Tag, kein Absturz um 51 %."""
    f = reihe("EXPE", "2011-12-19", [27.57, 28.55, 27.89, 29.15])
    s = splits(("EXPE", date(2011, 12, 21), "1/2"))
    aus, _ = _apply_actions(f, s, ausschuettung("EXPE", date(2011, 12, 21), 15.125))
    assert aus["close"].pct_change().iloc[2] == pytest.approx(27.89 / 2 / (28.55 - 15.125) - 1)


def test_abspaltung_die_zweimal_im_feed_steht_zaehlt_einmal():
    """EQT 2018-11-13: Split 1,837 und 15,78 $ beschreiben dieselbe Abspaltung."""
    f = reihe("EQT", "2018-11-09", [35.9, 34.64, 18.56, 17.48])
    s = splits(("EQT", date(2018, 11, 13), "1837/1000"))
    aus, _ = _apply_actions(f, s, ausschuettung("EQT", date(2018, 11, 13), 15.78))
    assert aus["close"].pct_change().iloc[2] == pytest.approx(18.56 * 1.837 / 34.64 - 1)


def test_register_streicht_eine_ausschuettung(tmp_path, monkeypatch):
    f = reihe("WMB", "2003-04-28", [6.96, 6.9, 7.0])
    d = ausschuettung("WMB", date(2003, 4, 29), 0.46)
    _register(tmp_path, monkeypatch, "  []")
    aus, _ = _apply_actions(f, pd.DataFrame(), d)
    assert aus["close"].pct_change().iloc[1] > 0.05
    _register(
        tmp_path, monkeypatch,
        "  - {code: WMB, von: 2003-04-01, bis: 2003-04-30, was: dividende, faktor: 0, grund: g}",
    )
    aus, _ = _apply_actions(f, pd.DataFrame(), d)
    assert aus["close"].pct_change().iloc[1] == pytest.approx(6.9 / 6.96 - 1)


def test_register_trennt_zwei_papiere_am_kurs(tmp_path, monkeypatch):
    """CBE 2005: Cooper Industries bei 140 $ und ein Papier bei 3 $, tageweise gemischt."""
    f = reihe("CBE", "2005-03-03", [143.2, 3.2, 141.92, 3.0, 141.24, 2.96])
    _register(
        tmp_path, monkeypatch,
        "  - {code: CBE, von: 2005-01-01, bis: 2005-03-09, was: verwerfen, art: kurs_unter,"
        " grenze: 40, grund: g}",
    )
    aus, _ = _apply_actions(f, pd.DataFrame(), pd.DataFrame())
    assert list(aus["close"]) == [143.2, 141.92, 141.24, 2.96], "nach dem Abschnitt bleibt alles"


@pytest.mark.parametrize(
    ("eintrag", "text"),
    [
        ("  - {code: A, tag: 2010-12-17, was: dividende, grund: g}", "faktor"),
        ("  - {code: A, tag: 2010-12-17, was: dividende, faktor: 0}", "grund"),
        ("  - {code: A, von: 2010-01-01, bis: 2010-02-01, was: verwerfen, art: kurs_unter}", "grenze"),
        ("  - {code: A, tag: 2010-12-17, was: niveau, grenze: 3, grund: g}", "grenze"),
    ],
)
def test_unvollstaendige_eintraege_fallen_auf(tmp_path, monkeypatch, eintrag, text):
    with pytest.raises(ValueError, match=text):
        _register(tmp_path, monkeypatch, eintrag)
