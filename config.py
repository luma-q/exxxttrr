"""All model settings in one place (the valuation date is an input of main.py)."""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # ---------------- option model ----------------
    include_options: bool = True     # False -> intrinsic value only

    # ---------------- valuation grid ----------------
    granularity: str = "DAILY+WEEKLY"  # 'DAILY' or 'DAILY+WEEKLY'
    daily_months: int = 1            # DAILY+WEEKLY: delivery months kept daily from the first day
                                     # (the intrinsic value is always solved on the daily grid)

    # ---------------- contract conventions ----------------
    ratchet_level: str = "start"     # level driving the ratchet factor of a day: 'start' (opening stock,
                                     # known when the day is nominated -> explicit rule) or 'end'
                                     # (closing stock -> implicit, more conservative)

    # ---------------- FO matching (not used by the independent model) ----------------
    # flow_cost: float = 1e-6        # EUR/MWh added to injection and withdrawal costs; value read from
    #                                # the FO output (FixedCost column), not from the script

    # ---------------- dates ----------------
    basis: float = 365.0             # Act/365 year fractions
    vol_blend_days: int = 5          # leg vol is blended if (leg start - expiry) < this many days

    # ---------------- option universe ----------------
    p_low: float = 0.05              # CS_IW kept if p_low < P(exercise) < p_high
    p_high: float = 0.95
    max_gap_days: int = 90           # CS_I / CS_W: periods at most this many days apart
    max_excl_prob: float = 0.5       # CS_I / CS_W: P(exercise) <= this
    min_value: float = 1e-6          # options worth less than this (EUR/MWh) are dropped

    # ---------------- solver ----------------
    time_limit: float = 600.0        # seconds

    # ---------------- risk ----------------
    with_risk: bool = True
    bump_price: float = 0.01         # EUR/MWh, delta / gamma
    bump_vol: float = 0.01           # 1 vol point
    bump_corr: float = 0.01          # 1 correlation point
    bump_df: float = 1e-4            # relative bump of discount factors

    def to_dict(self):
        return asdict(self)
