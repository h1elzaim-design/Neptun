"""Buy-and-Hold Baseline.

Triviale Baseline: hält jedes Papier, solange es handelbar ist. Existiert primär,
damit Sharpe / CAGR / MaxDD jeder anderen Strategie gegen ein realistisches
Benchmark verglichen werden kann. Wenn deine "Edge-Strategie" Buy-and-Hold nicht
schlägt, ist sie keine Edge.

**Warum das Signal an jedem Bar mit Kurs steht und nicht nur am ersten.** Bis
2026-12-22 gab es genau einen Entry je Symbol. Auf einem rekonstituierten
Universum fällt ein Papier heraus, der Runner verkauft es, und kommt es später
zurück, fehlte das zweite Signal: in `us_top500_liquid_v3` lagen so 37,5 % aller
Mitglied-Tage brach (docs/ENTSCHEIDUNGSPRUEFUNG.md, Befund 1). Außerhalb der
Mitgliedschaft ist der Kurs ``NaN``, ein Entry entsteht dort also nicht.

Für gehaltene Papiere ändert das Dauersignal nichts: geordert wird nur, wenn
sich die Menge der gehaltenen Papiere ändert. Und es ist robuster als ein
Einzelsignal, das verfällt, wenn am Folgetag gerade kein Kurs vorliegt.
"""

from __future__ import annotations

import pandas as pd

from quantrace.models import MarketData
from quantrace.strategy import Strategy


class BuyAndHold(Strategy):
    defaults: dict[str, object] = {}

    def generate_signals(self, data: MarketData) -> tuple[pd.DataFrame, pd.DataFrame]:
        close = self.close(data)
        entries = close.notna()
        exits = pd.DataFrame(False, index=close.index, columns=close.columns)
        return entries.astype(bool), exits.astype(bool)
