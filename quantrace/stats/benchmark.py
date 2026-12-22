"""Eine Strategie gegen ihre Messlatte, Tag für Tag.

Alle übrigen Gütemaße im Repo prüfen gegen null. Eine Long-only-Strategie
verdient aber die Marktprämie mit, ob sie etwas kann oder nicht: der
Bollinger-Sieger vom 2026-12-21 hatte einen DSR von 0,963 gegen null und von
0,447 gegen den Sharpe von Buy-and-Hold (docs/ENTSCHEIDUNGSPRUEFUNG.md,
Befund 3). Hier steht die zweite Frage: *mehr als der Markt?*

Drei Antworten auf denselben, tagesgenau ausgerichteten Renditen:

* **Sharpe-Differenz** mit Konfidenzintervall aus einem *gepaarten*
  stationären Bootstrap. Beide Reihen werden mit denselben Indizes gezogen,
  sonst ginge verloren, dass sie zusammen steigen und fallen, und das Intervall
  wäre grundlos breit.
* **Alpha, Beta, R²** aus einer Regression mit Newey-West-Fehlern.
* **PSR gegen den Sharpe der Messlatte** statt gegen null.

Rein: keine Dateien, kein Netz.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from quantrace.stats.attribution import factor_attribution
from quantrace.stats.bootstrap import (
    DEFAULT_CONFIDENCE,
    DEFAULT_SEED,
    default_block_length,
    stationary_bootstrap_indices,
)
from quantrace.stats.sharpe import annualised_sharpe, probabilistic_sharpe_ratio

#: Unter einem Handelsjahr sagt ein Vergleich mit dem Markt nichts.
MIN_OBS = 252
#: Ziehungen je Block. Der Index allein kostet Ziehungen × Tage × 8 Byte; am
#: Stück wären das bei 26 Jahren Tagesdaten über 100 MB, auf 512 MB Host zu viel.
_BLOCK = 100


@dataclass(frozen=True, slots=True)
class BenchmarkComparison:
    """Ergebnis von :func:`compare_to_benchmark`. Sharpe-Werte annualisiert."""

    n_obs: int
    start: str
    end: str
    sharpe: float
    benchmark_sharpe: float
    sharpe_diff: float
    diff_ci_low: float
    diff_ci_high: float
    confidence: float
    alpha_annual: float
    alpha_t_stat: float
    beta: float
    r_squared: float
    #: P(wahrer Sharpe > Sharpe der Messlatte), ohne Korrektur für Auswahl.
    psr_vs_benchmark: float

    def to_dict(self) -> dict[str, float | int | str]:
        return asdict(self)


def aligned_returns(strategy: pd.Series, benchmark: pd.Series) -> pd.DataFrame:
    """Renditen beider Kontoverläufe auf denselben Tagen.

    Ein gestitchter Walk-Forward hat Lücken: zwischen zwei Testabschnitten liegt
    das Embargo, und dort steht die Kurve still. Die Messlatte handelt weiter.
    Über die Lücke hinweg gerechnet stünde einer Rendite von null eine von
    Wochen gegenüber. Behalten wird deshalb nur ein Tag, dessen Vortag in
    **beiden** Reihen derselbe ist.
    """
    s = strategy[~strategy.index.duplicated(keep="last")].sort_index().dropna()
    b = benchmark[~benchmark.index.duplicated(keep="last")].sort_index().dropna()

    def mit_vortag(x: pd.Series, name: str) -> pd.DataFrame:
        return pd.DataFrame(
            {name: x.pct_change(), f"{name}_vortag": pd.Series(x.index, index=x.index).shift(1)}
        )

    df = mit_vortag(s, "strategy").join(mit_vortag(b, "benchmark"), how="inner")
    df = df[df["strategy_vortag"] == df["benchmark_vortag"]]
    return df[["strategy", "benchmark"]].replace([np.inf, -np.inf], np.nan).dropna()


def _sharpes(paths: np.ndarray, root: float) -> np.ndarray:
    mu = paths.mean(axis=1)
    sd = paths.std(axis=1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 1e-12, mu / sd * root, 0.0)


def compare_to_benchmark(
    strategy: pd.Series,
    benchmark: pd.Series,
    *,
    periods_per_year: float = 252.0,
    n_resamples: int = 1000,
    confidence: float = DEFAULT_CONFIDENCE,
    seed: int = DEFAULT_SEED,
) -> BenchmarkComparison:
    """Kontoverlauf einer Strategie gegen den ihrer Messlatte.

    Raises
    ------
    ValueError
        Weniger als :data:`MIN_OBS` gemeinsame Tage.
    """
    df = aligned_returns(strategy, benchmark)
    n = len(df)
    if n < MIN_OBS:
        raise ValueError(f"nur {n} gemeinsame Tage, gebraucht werden {MIN_OBS}")
    r = df["strategy"].to_numpy(dtype=float)
    m = df["benchmark"].to_numpy(dtype=float)

    sharpe = annualised_sharpe(r, periods_per_year=periods_per_year)
    bench = annualised_sharpe(m, periods_per_year=periods_per_year)

    root = math.sqrt(periods_per_year)
    rng = np.random.default_rng(seed)
    block = default_block_length(n)
    diffs: list[np.ndarray] = []
    for start in range(0, n_resamples, _BLOCK):
        idx = stationary_bootstrap_indices(
            n, n_resamples=min(_BLOCK, n_resamples - start), avg_block_len=block, rng=rng
        )
        diffs.append(_sharpes(r[idx], root) - _sharpes(m[idx], root))
    rand = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(np.concatenate(diffs), [rand, 1.0 - rand])

    reg = factor_attribution(r, m, ["benchmark"], periods_per_year=periods_per_year)
    psr = probabilistic_sharpe_ratio(
        r, benchmark_sharpe_annual=bench, periods_per_year=periods_per_year
    )
    return BenchmarkComparison(
        n_obs=n,
        start=df.index[0].date().isoformat(),
        end=df.index[-1].date().isoformat(),
        sharpe=float(sharpe),
        benchmark_sharpe=float(bench),
        sharpe_diff=float(sharpe - bench),
        diff_ci_low=float(lo),
        diff_ci_high=float(hi),
        confidence=confidence,
        alpha_annual=reg.alpha_annual,
        alpha_t_stat=reg.alpha_t_stat,
        beta=reg.exposures[0].beta,
        r_squared=reg.r_squared,
        psr_vs_benchmark=float(psr.psr),
    )


def series_from_points(points: Sequence[dict[str, object]]) -> pd.Series:
    """``[{date, value}]`` aus einem Ergebnis-JSON als Reihe."""
    return pd.Series(
        [float(p["value"]) for p in points],  # type: ignore[arg-type]
        index=pd.to_datetime([str(p["date"]) for p in points]),
        dtype=float,
    )


__all__ = [
    "MIN_OBS",
    "BenchmarkComparison",
    "aligned_returns",
    "compare_to_benchmark",
    "series_from_points",
]
