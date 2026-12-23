"""Ein kleiner erfundener Markt, auf dem sich die Zerlegung prüfen lässt."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantrace.models import MarketData, Timeframe


def erfundener_markt(n_aktien: int = 12, tage: int = 1500) -> MarketData:
    """Gemeinsamer Einbruch, eine Pleite, ein Börsengang, eine Kurslücke, ein Ausscheiden."""
    rng = np.random.default_rng(3)
    idx = pd.bdate_range("2010-01-04", periods=tage)
    markt = rng.normal(0.0005, 0.009, tage)
    markt[600:680] -= 0.007
    felder = {}
    for i in range(n_aktien):
        kurs = 50 * np.exp(np.cumsum(markt * (0.6 + 0.1 * i) + rng.normal(0, 0.012, tage)))
        felder[f"A{i:02d}"] = pd.DataFrame(
            {"open": kurs, "high": kurs * 1.01, "low": kurs * 0.99, "close": kurs, "volume": 1e6}, index=idx
        )
    # A03 verschwindet im Einbruch, A05 kommt später an die Börse, A07 hat eine Lücke.
    felder["A03"].iloc[640:] = np.nan
    felder["A05"].iloc[:300] = np.nan
    felder["A07"].iloc[610:614] = np.nan
    rahmen = pd.concat(felder, axis=1)
    rahmen.columns.names = ["symbol", "field"]
    mitglied = pd.DataFrame(True, index=idx, columns=list(felder))
    mitglied.loc[idx[650] :, "A09"] = False
    return MarketData(
        universe="erfunden", symbols=list(felder), timeframe=Timeframe.DAILY, start=idx[0].date(),
        end=idx[-1].date(), provider="synthetic", frame=rahmen, tradable=mitglied,
        cost_class="us_equity_liquid",
    )
