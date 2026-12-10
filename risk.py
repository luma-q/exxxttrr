"""
Risk on the optimal basket (the basket is held fixed under small perturbations).
  firm positions : PV_p = DF_p (W_p CF_W(p) - I_p CF_I(p))  ->  delta DF_p (W_p - I_p)
  options        : bump-and-reprice of the held options (central differences).
Delta / gamma: parallel shift of all forwards of a delivery month.
Vega: per month, per vol point (both leg vols of that month bumped); correlation vega per correlation point.
Theta: option value change for one calendar day. Zero-coupon: DF_m dPV/dDF_m per delivery month.
"""
from dataclasses import fields, replace

import numpy as np
import pandas as pd

from pricing import Legs, price


def compute_risk(periods, universe, sol, cfg, tol=1e-6):
    t, months = periods.table, periods.months
    Mn = len(months)
    held = np.nonzero(sol.O > tol)[0]                         # only the options in the basket are repriced
    q = sol.O[held]
    legs = Legs(**{f.name: getattr(universe.legs, f.name)[held] for f in fields(Legs)})
    m1 = t.m.values[universe.options.i.values[held].astype(int)]
    m2 = t.m.values[universe.options.j.values[held].astype(int)]
    value = lambda L: float((price(L)[0] * q).sum()) if len(q) else 0.0
    by_month = lambda x: pd.Series(x).groupby(t.m.values).sum().reindex(range(Mn), fill_value=0).values
    base = value(legs)
    out = {"option_value": base}

    # ---------------- delta / gamma ----------------
    h = cfg.bump_price
    shift = lambda dm: replace(legs, F1=legs.F1 + dm[m1], F2=legs.F2 + dm[m2])
    unit = np.eye(Mn) * h
    d_firm = by_month(t.DF.values * (sol.W - sol.I))
    d_opt = np.array([(value(shift(unit[a])) - value(shift(-unit[a]))) / (2 * h) for a in range(Mn)])
    out["delta"] = pd.DataFrame({"month": months, "firm": d_firm, "options": d_opt, "total": d_firm + d_opt})

    G = np.zeros((Mn, Mn))
    for a in range(Mn):
        for b in range(a, Mn):
            ea, eb = unit[a], unit[b]
            if a == b:
                G[a, a] = (value(shift(ea)) - 2 * base + value(shift(-ea))) / h**2
            else:
                G[a, b] = G[b, a] = (value(shift(ea + eb)) - value(shift(ea - eb))
                                     - value(shift(-ea + eb)) + value(shift(-ea - eb))) / (4 * h**2)
    out["gamma"] = pd.DataFrame(G, index=months, columns=months)

    # ---------------- vega ----------------
    hv = cfg.bump_vol
    V = np.zeros(Mn)
    for a in range(Mn):
        up_ = replace(legs, s1=legs.s1 + hv * (m1 == a), s2=legs.s2 + hv * (m2 == a))
        dn_ = replace(legs, s1=legs.s1 - hv * (m1 == a), s2=legs.s2 - hv * (m2 == a))
        V[a] = (value(up_) - value(dn_)) / 2                    # per vol point
    out["vega"] = pd.DataFrame({"month": months, "vega_per_vol_point": V})
    off = m1 != m2
    hc = cfg.bump_corr
    out["correl_vega"] = (value(replace(legs, rho=np.minimum(legs.rho + hc * off, 1.0)))
                          - value(replace(legs, rho=legs.rho - hc * off))) / 2

    # ---------------- theta ----------------
    out["theta_1d"] = value(replace(legs, T=np.maximum(legs.T - 1.0 / cfg.basis, 0.0))) - base

    # ---------------- zero-coupon ----------------
    hz = cfg.bump_df
    zc_firm = by_month(t.DF.values * (sol.W * t.CF_W.values - sol.I * t.CF_I.values))
    zc_opt = np.zeros(Mn)
    for a in range(Mn):
        f1, f2 = 1 + hz * (m1 == a), 1 + hz * (m2 == a)
        zc_opt[a] = (value(replace(legs, DF1=legs.DF1 * f1, DF2=legs.DF2 * f2))
                     - value(replace(legs, DF1=legs.DF1 * (2 - f1), DF2=legs.DF2 * (2 - f2)))) / (2 * hz)
    out["zero_coupon"] = pd.DataFrame({"month": months, "firm": zc_firm, "options": zc_opt, "total": zc_firm + zc_opt})
    return out
