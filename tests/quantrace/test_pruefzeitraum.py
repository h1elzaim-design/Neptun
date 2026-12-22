"""Der gesperrte Zeitraum (docs/FORSCHUNGSREGELN.md): Regel, Befehl und CLI."""

from __future__ import annotations

from datetime import date, datetime

import pytest
from typer.testing import CliRunner

from quantrace import cli, ergebnisdatei, pruefzeitraum, run_command
from quantrace.pruefzeitraum import PruefzeitraumError

RUN_ID = "3f0c1b1e-0000-4000-8000-000000000001"


def _pruefe(ende="2021-12-31", strategie="sma_crossover", purpose="research", start="2010-01-01", **k):
    pruefzeitraum.pruefe(strategie=strategie, purpose=purpose, start=start, ende=ende, **k)


def test_grenze_steht_in_der_governance():
    assert pruefzeitraum.beginn() == date(2022, 1, 1)
    assert pruefzeitraum.suchende() == date(2021, 12, 31)


@pytest.mark.parametrize("inhalt", ["{}", "holdout: {}", "holdout: {start: bald}"])
def test_ohne_grenze_startet_keine_forschung(tmp_path, inhalt):
    pfad = tmp_path / "governance.yaml"
    pfad.write_text(inhalt)
    with pytest.raises(PruefzeitraumError, match="holdout.start"):
        _pruefe(pfad=pfad)
    with pytest.raises(PruefzeitraumError, match="nicht lesbar"):
        _pruefe(pfad=tmp_path / "fehlt.yaml")


def test_forschung_darf_bis_zum_letzten_tag_der_suche():
    _pruefe("2021-12-31")
    _pruefe(datetime(2021, 12, 31))


@pytest.mark.parametrize("ende", ["2022-01-01", "2026-09-04", date(2024, 1, 1)])
def test_forschung_danach_wird_abgelehnt(ende):
    with pytest.raises(PruefzeitraumError, match="01.01.2022 ist für die Schlussprüfung gesperrt"):
        _pruefe(ende)


def test_verdrehtes_fenster_und_fehlendes_ende_sind_kein_ausweg():
    with pytest.raises(PruefzeitraumError):
        _pruefe("2021-01-01", start="2023-01-01")
    for ende in (None, "", "bald"):
        with pytest.raises(PruefzeitraumError, match="gültiges Ende"):
            _pruefe(ende)


def test_messlatte_und_testlauf_sind_frei():
    _pruefe("2026-09-04", strategie="buy_and_hold")
    for purpose in ("smoke", None, "", "reserch"):  # Tippfehler gilt als Testlauf
        _pruefe("2026-09-04", purpose=purpose)


def test_ein_graph_namens_buy_and_hold_ist_keine_messlatte():
    with pytest.raises(PruefzeitraumError):
        _pruefe("2026-09-04", strategie="graph:buy_and_hold")


def test_schlusspruefung_beginnt_genau_an_der_grenze():
    _pruefe("2026-09-04", start="2022-01-01", schlusspruefung=True)
    for start in ("2010-01-01", "2023-01-01"):
        with pytest.raises(PruefzeitraumError, match="beginnt am"):
            _pruefe("2026-09-04", start=start, schlusspruefung=True)
    with pytest.raises(PruefzeitraumError, match="Ende"):
        _pruefe("2022-01-01", start="2022-01-01", schlusspruefung=True)
    for k in ({"purpose": "smoke"}, {"strategie": "buy_and_hold"}):
        with pytest.raises(PruefzeitraumError, match="nur für eine Strategie"):
            _pruefe("2026-09-04", start="2022-01-01", schlusspruefung=True, **k)


def test_fehlendes_ende_wird_zum_suchende():
    f = pruefzeitraum.mit_suchende
    assert f("macd", "research", None) == {"end": "2021-12-31"}
    assert f("macd", "research", {"end": "2015-01-01"}) == {"end": "2015-01-01"}
    assert f("macd", "smoke", {}) == {}
    assert f("buy_and_hold", "research", {}) == {}


@pytest.mark.parametrize(
    "ergebnis",
    [
        {"end": "2022-06-01"},
        {"end": "2021-12-31", "coverage": {"actual_end": "2022-06-01"}},
        {"folds": [{"test_end": "2020-01-01"}, {"test_end": "2022-06-01"}]},
        {"runs": [{"result": {"end": "2022-06-01"}}]},
        {"result": {"end": "2022-06-01"}},
    ],
)
def test_ende_wird_in_jeder_form_gefunden(ergebnis):
    assert pruefzeitraum.ende_von(ergebnis) == date(2022, 6, 1)
    assert pruefzeitraum.beruehrt(pruefzeitraum.ende_von(ergebnis))


def test_ohne_ende_ist_nichts_gesehen():
    assert pruefzeitraum.ende_von({"sharpe": 1.0}) is None
    assert not pruefzeitraum.beruehrt(None)


# --- Befehl und CLI ----------------------------------------------------------


@pytest.mark.parametrize("befehl", ["backtest", "sweep", "walkforward"])
def test_cli_lehnt_forschung_im_gesperrten_zeitraum_ab(befehl, monkeypatch):
    """Vor dem Laden: kein Kurs wird gelesen."""
    monkeypatch.setattr(cli, "_universe_data", lambda *a, **k: pytest.fail("darf nicht laden"))
    argv = [befehl, "--strategy", "sma_crossover", "--universe", "us_core_etfs"]
    argv += ["--start", "2010-01-01", "--end", "2022-01-03", "--purpose", "research"]
    r = CliRunner().invoke(cli.app, argv, env={"COLUMNS": "400"})
    assert r.exit_code == 2
    assert "gesperrt" in r.output


def test_cli_schlusspruefung_verlangt_eine_run_id(monkeypatch):
    monkeypatch.setattr(cli, "_universe_data", lambda *a, **k: pytest.fail("darf nicht laden"))
    argv = ["backtest", "--strategy", "sma_crossover", "--universe", "us_core_etfs"]
    argv += ["--start", "2022-01-01", "--end", "2026-09-04", "--purpose", "research"]
    r = CliRunner().invoke(cli.app, [*argv, "--schlusspruefung", "ja"], env={"COLUMNS": "400"})
    assert r.exit_code == 2
    assert "Run-ID" in r.output


FENSTER = {"start": "2022-01-01", "end": "2026-09-04"}


def test_befehl_traegt_spur_und_schlusspruefung():
    params = {**FENSTER, "fast": 10, "schlusspruefung": RUN_ID}
    argv = run_command.command_for("sma_crossover", "u", "single", params, purpose="research")
    assert argv[argv.index("--purpose") + 1] == "research"
    assert argv[argv.index("--schlusspruefung") + 1] == RUN_ID
    assert '"schlusspruefung"' not in " ".join(argv)  # kein Strategie-Parameter


@pytest.mark.parametrize("mode", ["sweep", "wf"])
def test_schlusspruefung_ist_nie_eine_suche(mode):
    with pytest.raises(ValueError, match="Einzellauf"):
        run_command.command_for("macd", "u", mode, {**FENSTER, "schlusspruefung": RUN_ID})


def test_dateiname_trennt_suchfeld_und_spur():
    fest = ("sweep_macd", "u", date(2010, 1, 1), date(2021, 12, 31))
    a = ergebnisdatei.name(*fest, "research", {"fast": [5]})
    b = ergebnisdatei.name(*fest, "research", {"fast": [6]})
    assert a != b != ergebnisdatei.name(*fest, "smoke", {"fast": [6]})
    assert ergebnisdatei.name(*fest, "research") == "sweep_macd__u__2010-01-01__2021-12-31.json"
