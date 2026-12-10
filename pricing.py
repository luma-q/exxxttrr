"""
Calendar spread option pricer (lognormal).

Every option has the payoff
        (X_T)^+ ,  X = DF2 (F2 + e2) - DF1 (F1 + e1)
    leg 1 (paid)     : forward F1 of period p1, fixed cost term e1, discount DF1
    leg 2 (received) : forward F2 of period p2, e2, DF2
With A1 = DF1 F1, A2 = DF2 F2 and K = DF2 e2 - DF1 e1 this is (A2 - A1 + K)^+, already discounted.
Two correlated lognormal legs; the shifted leg A2 + K is moment matched, then Margrabe.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class Legs:
    """Vectorised option description (all arrays of the same length)."""
    F1: np.ndarray; F2: np.ndarray
    DF1: np.ndarray; DF2: np.ndarray
    e1: np.ndarray; e2: np.ndarray
    T: np.ndarray
    s1: np.ndarray = None            # leg vols
    s2: np.ndarray = None
    rho: np.ndarray = None           # leg correlation

    def moneyness(self):
        return self.DF2 * (self.F2 + self.e2) - self.DF1 * (self.F1 + self.e1)


def lognormal_spread(A1, A2, K, T, s1, s2, rho):
    """
    E[(A2 e^{..} + K - A1 e^{..})^+] with lognormal legs of means A1, A2.
    General case - moment matching of the shifted leg A2 + K:
        sK^2  = ln[(A2^2 e^{s2^2 T} + 2 A2 K + K^2)/(A2 + K)^2] / T
        rhoK  = ln[(A2 e^{rho s1 s2 T} + K)/(A2 + K)] / (T sK s1)
        s^2   = sK^2 + s1^2 - 2 rhoK sK s1
        V     = (A2 + K) N(d+) - A1 N(d-),  d+- = [ln((A2+K)/A1) +- s^2 T/2]/(s sqrt T)
        P(exercise) = N(d''), d'' = [ln((A2+K)/A1) - (sK^2 - s1^2) T/2]/(s sqrt T)
    Degenerate case s1 == s2, rho == 1 (one Brownian motion): payoff (a X + K)^+, a = A2 - A1
    -> Black call (a>0, K<0), Black put (a<0, K>0), else deterministic.
    T = 0 -> intrinsic.
    """
    A1, A2, K, T, s1, s2, rho = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, float))
                                                      for x in (A1, A2, K, T, s1, s2, rho)))
    val, prob = np.maximum(A2 - A1 + K, 0.0), (A2 - A1 + K > 0) * 1.0      # T = 0
    live = T > 0
    deg = live & (np.abs(s1 - s2) < 1e-12) & (rho >= 1 - 1e-12)
    g = live & ~deg
    with np.errstate(all="ignore"):
        a1, a2, k, t, v1, v2, r = (x[g] for x in (A1, A2, K, T, s1, s2, rho))
        sk2 = np.log((a2**2 * np.exp(v2**2 * t) + 2 * a2 * k + k**2) / (a2 + k) ** 2) / t
        sk = np.sqrt(np.maximum(sk2, 0))
        rk = np.log((a2 * np.exp(r * v1 * v2 * t) + k) / (a2 + k)) / t / (sk * v1)
        var = sk**2 + v1**2 - 2 * rk * sk * v1
        # rho_K may leave [-1, 1] slightly; it is kept as is and only clipped if the variance turns negative
        var = np.where(var < 0, sk**2 + v1**2 - 2 * np.clip(rk, -1, 1) * sk * v1, var)
        s = np.sqrt(np.maximum(var, 1e-16))
        L = np.log((a2 + k) / a1); st = s * np.sqrt(t)
        val[g] = (a2 + k) * norm.cdf((L + 0.5 * s**2 * t) / st) - a1 * norm.cdf((L - 0.5 * s**2 * t) / st)
        prob[g] = norm.cdf((L - 0.5 * (sk**2 - v1**2) * t) / st)

        a, k, t, v = A2[deg] - A1[deg], K[deg], T[deg], s1[deg]
        sq = v * np.sqrt(t)
        call, put = (a > 0) & (k < 0), (a < 0) & (k > 0)
        Lc, Lp = np.log(a / (-k)), np.log(-a / k)
        vc = a * norm.cdf(Lc / sq + sq / 2) + k * norm.cdf(Lc / sq - sq / 2)
        vp = k * norm.cdf(-(Lp / sq - sq / 2)) + a * norm.cdf(-(Lp / sq + sq / 2))
        val[deg] = np.select([call, put], [vc, vp], np.maximum(a + k, 0.0))
        prob[deg] = np.select([call, put], [norm.cdf(Lc / sq - sq / 2), norm.cdf(-(Lp / sq - sq / 2))],
                              (a + k > 0) * 1.0)
    return val, prob


def price(legs: Legs):
    """Value (PV, EUR/MWh) and exercise probability of every option."""
    K = legs.DF2 * legs.e2 - legs.DF1 * legs.e1
    return lognormal_spread(legs.DF1 * legs.F1, legs.DF2 * legs.F2, K, legs.T, legs.s1, legs.s2, legs.rho)
