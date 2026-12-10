"""
Storage optimisation as a linear programme.

Decision variables (column blocks, in this order)
  W[p], I[p]  >= 0     firm withdrawal / injection of period p (MWh)
  O[k]        >= 0     quantity of option k of the universe (MWh)
  SLB[p]               end-of-period inventory if every inventory-LOWERING option is exercised
  SUB[p]               end-of-period inventory if every inventory-RAISING option is exercised
An option on (i, j) moves one MWh from the paid leg i to the received leg j: net injection +o in i,
net withdrawal +o in j, inventory +o between i and j if i < j ("up"), -o between j and i if i > j ("down").

Objective (maximised, present value)
  sum_p DF_p (W_p CF_W(p) - I_p CF_I(p)) + sum_k O_k V_k

Constraints (level before period 0 = S0)
  inventory  SUB_p = SUB_{p-1} + I_p - W_p + sum_{up, i=p} O - sum_{up, j=p} O      (SLB: same with down)
  bounds     Smin_p <= SLB_p ,  SUB_p <= Smax_p
  final      S0 + sum_p (I_p - W_p) = final level                    (options are level-neutral at the end)
  cover      sum_{I options, j=p} O <= I_p ;  sum_{W options, i=p} O <= W_p
             (gross flows: cover bought by injecting and withdrawing on the same day pays its true
             cost DF (K0I + K0W) in the objective, so no artificial cost is needed)
  injection  I_p - W_p + sum_{i=p} O <= hub_I(p)  and  <= cap_I(p) g_I(L)
  withdrawal W_p - I_p + sum_{j=p} O <= hub_W(p)  and  <= cap_W(p) g_W(L)
             g = concave ratchet factor, one row per linear piece; L = level at the start of the period
             (cfg.ratchet_level 'start', L_{p-1}) or at its end ('end', L_p);
             worst case over [SLB, SUB]: SLB on rising pieces, SUB on falling pieces.
Reported firm flows: the net flow W_p - I_p split into its positive and negative parts (the value is
unchanged; a same-day inject/withdraw is only kept by the LP when it covers options).
"""
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


class _Rows:
    """Constraint rows  sum_c A[r, c] x_c  (<= or =)  rhs[r], stored as COO triplets."""

    def __init__(self):
        self.r, self.c, self.v, self.rhs = [], [], [], []

    def new(self, rhs):
        self.rhs.append(float(rhs))
        return len(self.rhs) - 1

    def add(self, row, cols, vals):
        cols = np.atleast_1d(cols)
        vals = np.broadcast_to(np.asarray(vals, float), cols.shape)
        self.r.append(np.full(len(cols), row)); self.c.append(cols); self.v.append(vals)

    def matrix(self, nvar):
        if not self.rhs:
            return None, None
        cat = lambda L, dt: np.concatenate(L).astype(dt)
        A = sp.csr_matrix((cat(self.v, float), (cat(self.r, int), cat(self.c, int))), shape=(len(self.rhs), nvar))
        return A, np.array(self.rhs)


@dataclass
class Solution:
    message: str
    mtm: float
    W: np.ndarray; I: np.ndarray; O: np.ndarray; SLB: np.ndarray; SUB: np.ndarray
    n_vars: int; n_rows: int; seconds: float


def _pieces(tab, hi):
    """(slope, intercept) of each linear piece of a concave ratchet table; error if not concave."""
    s, g = np.asarray(tab.levels, float), np.asarray(tab.factors, float)
    ds, dg = np.diff(s), np.diff(g)
    if np.any((ds <= 1e-9 * hi) & (np.abs(dg) > 1e-12)):
        raise ValueError("ratchet table with a vertical step: not supported")
    w = ds > 1e-9 * hi
    a = dg[w] / ds[w]
    if np.any(np.diff(a) > 1e-12):
        raise ValueError("non-concave ratchet table: not supported")
    return [(ak, gk - ak * sk) for ak, gk, sk in zip(a, g[:-1][w], s[:-1][w])] or [(0.0, g[0])]


def build_and_solve(periods, universe, contract, cfg):
    t = periods.table
    S0 = contract.initial_level
    N, M = len(t), len(universe)
    o = universe.options
    typ = o["type"].values.astype(str) if M else np.zeros(0, str)
    oi = o["i"].values.astype(int) if M else np.zeros(0, int)
    oj = o["j"].values.astype(int) if M else np.zeros(0, int)
    up, down = oi < oj, oi > oj
    if cfg.ratchet_level not in ("start", "end"):
        raise ValueError(f"ratchet_level {cfg.ratchet_level} not supported")
    lag = 1 if cfg.ratchet_level == "start" else 0      # ratchet level = end of period p - lag

    cW, cI, cO = 0, N, 2 * N
    cSLB, cSUB = 2 * N + M, 3 * N + M
    nvar = 4 * N + M
    E, U = _Rows(), _Rows()                    # equalities, inequalities (<=)
    P = np.arange(N)

    # ---------------- inventory recursions ----------------
    for mask, c0 in ((up, cSUB), (down, cSLB)):
        for p in range(N):
            r = E.new(S0 if p == 0 else 0.0)
            E.add(r, [c0 + p, cI + p, cW + p], [1.0, -1.0, 1.0])
            if p > 0:
                E.add(r, c0 + p - 1, -1.0)
            E.add(r, cO + np.nonzero(mask & (oi == p))[0], -1.0)
            E.add(r, cO + np.nonzero(mask & (oj == p))[0], 1.0)

    # ---------------- final level ----------------
    r = E.new(contract.final_level - S0); E.add(r, cI + P, 1.0); E.add(r, cW + P, -1.0)

    # ---------------- cover of shift options ----------------
    for p in range(N):
        for kind, leg, cols in (("I", oj, [cI]), ("W", oi, [cW])):
            k = np.nonzero((typ == kind) & (leg == p))[0]
            if len(k):
                r = U.new(0.0); U.add(r, cO + k, 1.0); U.add(r, cols[0] + p, -1.0)

    # ---------------- rates: hub and storage with ratchets ----------------
    hi = max(float(t.Smax.max()), contract.ref_capacity)
    for side in ("I", "W"):
        cap, hub = t["cap_" + side].values, t["hub_" + side].values
        tables = contract.ratchets.get(side, [])
        for p in range(N):
            ks = np.nonzero(oi == p)[0] if side == "I" else np.nonzero(oj == p)[0]
            cols = [cI + p, cW + p] if side == "I" else [cW + p, cI + p]

            def flow_row(rhs):
                r = U.new(rhs); U.add(r, cols, [1.0, -1.0]); U.add(r, cO + ks, 1.0)
                return r

            tid = int(t["ratchet_" + side].iloc[p])
            if tid < 0 or cap[p] == 0:
                flow_row(min(cap[p], hub[p]))
                continue
            if np.isfinite(hub[p]):
                flow_row(hub[p])
            q = p - lag                                           # period whose end level drives g
            for a, b in _pieces(tables[tid], hi):                 # flow <= cap (b + a L)
                if abs(a) < 1e-15:
                    flow_row(cap[p] * b)
                elif q < 0:
                    flow_row(cap[p] * (b + a * S0))
                else:
                    r = flow_row(cap[p] * b)
                    U.add(r, (cSLB if a > 0 else cSUB) + q, -cap[p] * a)

    # ---------------- objective ----------------
    c = np.zeros(nvar)
    c[cW:cW + N] = -t.DF.values * t.CF_W.values
    c[cI:cI + N] = t.DF.values * t.CF_I.values
    if M:
        c[cO:cO + M] = -o["value"].values
    bounds = [(0, None)] * (2 * N + M) + [(lo, None) for lo in t.Smin.values] \
        + [(None, up_) for up_ in t.Smax.values]

    Aeq, beq = E.matrix(nvar)
    Aub, bub = U.matrix(nvar)
    t0 = time.perf_counter()
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs",
                  options={"time_limit": cfg.time_limit})
    sec = time.perf_counter() - t0
    if res.x is None:
        raise RuntimeError(f"optimisation failed: {res.message}")
    x = res.x
    net = x[cW:cW + N] - x[cI:cI + N]                   # net withdrawal
    return Solution(message=res.message, mtm=-res.fun,
                    W=np.maximum(net, 0.0), I=np.maximum(-net, 0.0), O=x[cO:cO + M], SLB=x[cSLB:cSLB + N], SUB=x[cSUB:cSUB + N],
                    n_vars=nvar, n_rows=len(E.rhs) + len(U.rhs), seconds=sec)
