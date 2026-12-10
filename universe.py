"""
Option universe: every ordered pair of periods (i, j), i != j, and three CSO types
(i = paid leg, j = received leg):
  IW : inject in i, withdraw in j      X = DF_j CF_W(j) - DF_i CF_I(i)
  I  : move firm injection j -> i      X = DF_j CF_I(j) - DF_i CF_I(i)
  W  : move firm withdrawal i -> j     X = DF_j CF_W(j) - DF_i CF_W(i)
with CF_I = F + K0I and CF_W = F - K0W. For i > j the option lowers the inventory between j and i.
Filters:
  IW    : kept if p_low < P(exercise) < p_high (above p_high it is left to the firm LP variables).
  I, W  : kept if the gap between the two periods <= max_gap_days and P(exercise) <= max_excl_prob.
  all   : dropped if a leg has no capacity or if the value is below min_value.
Leg vols: sigma_M (MonthlyVol), or the blend
          sigma^2 = (tau sigma_M^2 + D_m/2 sigma_F^2) / (tau + D_m/2)
  if (leg start - expiry) < vol_blend_days or the expiry is inside the leg month;
  tau = days from as-of to the end of the month before the leg month, D_m = days in the leg month.
Correlation rho(m_i, m_j) from correlation.csv, 1 inside a month.
"""
from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from pricing import Legs, price

TYPES = ("IW", "I", "W")


@dataclass
class Universe:
    options: pd.DataFrame     # one row per kept option: type, i, j, value, prob, T, moneyness
    legs: Legs                # pricing inputs of the kept options (same order), used by risk.py

    def __len__(self):
        return len(self.options)


def empty_universe():
    z = np.zeros(0)
    return Universe(pd.DataFrame(columns=["type", "i", "j", "value", "prob", "T", "moneyness"]),
                    Legs(z, z, z, z, z, z, z, z, z, z))


def leg_vol(leg_start, expiry, sm, sf, as_of, blend_days):
    leg_start, expiry = pd.DatetimeIndex(leg_start), pd.DatetimeIndex(expiry)
    m0 = leg_start.to_period("M").to_timestamp()
    tau = np.maximum((m0 - pd.Timedelta(days=1) - as_of).days.values, 0).astype(float)
    half = m0.days_in_month.values / 2.0
    blend = np.sqrt((tau * sm**2 + half * sf**2) / (tau + half))
    use_blend = ((leg_start - expiry).days.values < blend_days) | (expiry >= m0)
    return np.where(use_blend, blend, sm)


def build_universe(periods, market, as_of, cfg):
    t = periods.table
    i_all, j_all = np.nonzero(~np.eye(len(t), dtype=bool))
    start, end = t["start"].values, t["end"].values
    gap = np.maximum(start[j_all] - end[i_all], start[i_all] - end[j_all]) / np.timedelta64(1, "D")
    capI = np.minimum(t.cap_I.values, t.hub_I.values) > 0
    capW = np.minimum(t.cap_W.values, t.hub_W.values) > 0
    m = t["m"].values
    sm, sf = market.lognormal_vols(periods.months)
    R = market.correlation(periods.months)
    K0I, K0W = t.K0I.values, t.K0W.values

    frames, legs_list = [], []
    for typ in TYPES:
        if typ == "IW":
            keep = capI[i_all] & capW[j_all]
        elif typ == "I":
            keep = capI[i_all] & (gap <= cfg.max_gap_days)
        else:
            keep = capW[j_all] & (gap <= cfg.max_gap_days)
        i, j = i_all[keep], j_all[keep]
        if len(i) == 0:
            continue
        e1 = {"IW": K0I[i], "I": K0I[i], "W": -K0W[i]}[typ]
        e2 = {"IW": -K0W[j], "I": K0I[j], "W": -K0W[j]}[typ]
        ex = t["expiry_date"].values[np.minimum(i, j)]           # expiry of the earlier period
        legs = Legs(F1=t.F.values[i], F2=t.F.values[j], DF1=t.DF.values[i], DF2=t.DF.values[j],
                    e1=e1, e2=e2, T=np.minimum(t["T"].values[i], t["T"].values[j]),
                    s1=leg_vol(start[i], ex, sm[m[i]], sf[m[i]], as_of, cfg.vol_blend_days),
                    s2=leg_vol(start[j], ex, sm[m[j]], sf[m[j]], as_of, cfg.vol_blend_days),
                    rho=np.where(m[i] == m[j], 1.0, R[m[i], m[j]]))
        v, p = price(legs)
        ok = ((p > cfg.p_low) & (p < cfg.p_high)) if typ == "IW" else (p <= cfg.max_excl_prob)
        idx = np.nonzero(ok & (v > cfg.min_value))[0]
        frames.append(pd.DataFrame({"type": typ, "i": i[idx], "j": j[idx], "value": v[idx], "prob": p[idx],
                                    "T": legs.T[idx], "moneyness": legs.moneyness()[idx]}))
        legs_list.append(Legs(**{f.name: getattr(legs, f.name)[idx] for f in fields(Legs)}))
    if not frames:
        return empty_universe()
    legs = Legs(**{f.name: np.concatenate([getattr(L, f.name) for L in legs_list]) for f in fields(Legs)})
    return Universe(pd.concat(frames, ignore_index=True), legs)
