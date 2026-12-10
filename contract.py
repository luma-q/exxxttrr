"""
EXSTOR deal script -> Contract (daily curves).

Script conventions:
  BLOCK_BEGIN ... BLOCK_END               one block per constraint family
  FROM ddMMMyy TO ddMMMyy value[%]        time series (rates in % of SCALER, costs in EUR/MWh)
  FROM ddMMMyy TO ddMMMyy                 (alone) sub-period of a ratchet table
  STORAGE_LEVEL x% REDUCTION_FACTOR y%    ratchet point (level in % of the CAPACITY_MAX SCALER)
  PIVOT_DATE ddMMMyy REDUCTION_FACTOR y%  min/max capacity pivot (linear between pivots)
  KEY value                               SCALER, *_UNIT, INITIAL_LEVEL, FINAL_LEVEL ...
  /* ...                                  comment
Blocks not listed in SUPPORTED / IGNORED raise an error, so nothing is silently skipped.
"""
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from periods import parse_script_date as _d

_DATE = r"(\d{2}[A-Z]{3}\d{2})"

SUPPORTED = {
    "INJECTION_CAPACITY_DEPENDENCY": None, 
    "WITHDRAWAL_CAPACITY_DEPENDENCY": None,
    "INJECTION_TIME_DEPENDENCY_STOR": "INJECTION_UNIT", 
    "INJECTION_TIME_DEPENDENCY_HUB": "INJECTION_UNIT",
    "WITHDRAWAL_TIME_DEPENDENCY_STOR": "WITHDRAWAL_UNIT", 
    "WITHDRAWAL_TIME_DEPENDENCY_HUB": "WITHDRAWAL_UNIT",
    "INJECTION_COST": "INJECTION_COST_UNIT", 
    "WITHDRAWAL_COST": "WITHDRAWAL_COST_UNIT",
    "CAPACITY_MIN_CONSTRAINTS": "CAPACITY_UNIT", 
    "CAPACITY_MAX_CONSTRAINTS": "CAPACITY_UNIT",
    "STORAGE_INITIAL_FINAL_LEVELS": "CAPACITY_UNIT",
}
IGNORED = {"EXERCICE_DATES", "PHYSICAL"}          # exercise dates come from forwards.csv
ALLOWED_UNITS = {"MWH/DAILY", "EUR/MWH", "MWH"}


def _num(v):
    return float(str(v).replace(",", ""))


# ------------------------------------------------------------------------------------------
# 1) text -> nested dict
# ------------------------------------------------------------------------------------------
def parse_script(text):
    """Return {'header': {KEY: value}, BLOCK: {'rows': DataFrame, KEY: value}}."""
    out, cur, sub = {"header": {}}, None, None
    for raw in text.splitlines():
        s = raw.split("/*")[0].strip()
        if not s:
            continue
        if m := re.match(r"([A-Z_]+)_BEGIN$", s):
            cur, sub = m.group(1), None
            if cur not in SUPPORTED and cur not in IGNORED:
                raise ValueError(f"script block {cur} is not supported")
            out[cur] = {"rows": []}
            continue
        if re.match(r"[A-Z_]+_END$", s):
            cur = None
            continue
        if cur is None:                                  # header line, e.g. PERIOD 01APR24-31MAR28
            k, _, v = s.partition(" ")
            out["header"][k] = v.strip()
            continue
        if cur in IGNORED:
            continue
        b = out[cur]
        if m := re.match(rf"FROM {_DATE} TO {_DATE}$", s):
            sub = (_d(m.group(1)), _d(m.group(2)))
        elif m := re.match(rf"FROM {_DATE} TO {_DATE}\s+([-\d.]+)\s*(%?)$", s):
            v = float(m.group(3)) / (100.0 if m.group(4) else 1.0)
            b["rows"].append({"from": _d(m.group(1)), "to": _d(m.group(2)), "value": v})
        elif m := re.match(r"STORAGE_LEVEL ([\d.]+)% REDUCTION_FACTOR ([\d.]+)%$", s):
            b["rows"].append({"from": sub[0] if sub else pd.Timestamp.min, "to": sub[1] if sub else pd.Timestamp.max,
                              "level": float(m.group(1)) / 100, "factor": float(m.group(2)) / 100})
        elif m := re.match(rf"PIVOT_DATE {_DATE} REDUCTION_FACTOR ([\d.]+)%$", s):
            b["rows"].append({"date": _d(m.group(1)), "factor": float(m.group(2)) / 100})
        else:
            k, _, v = s.partition(" ")
            b[k] = v.strip()
    for k, b in out.items():
        if k != "header":
            b["rows"] = pd.DataFrame(b["rows"])
            unit = SUPPORTED.get(k)
            if unit and unit in b and b[unit].replace(" ", "") not in ALLOWED_UNITS:
                raise ValueError(f"{k}: unit {b[unit]} not supported")
    return out


# ------------------------------------------------------------------------------------------
# 2) nested dict -> daily curves
# ------------------------------------------------------------------------------------------
@dataclass
class RatchetTable:
    """Rate factor g(level): piecewise linear through (levels [MWh], factors [0..1])."""
    start: pd.Timestamp
    end: pd.Timestamp
    levels: np.ndarray
    factors: np.ndarray


@dataclass
class Contract:
    raw: dict
    start: pd.Timestamp
    end: pd.Timestamp
    ref_capacity: float                  # MWh (CAPACITY_MAX SCALER); STORAGE_LEVEL % refer to it
    initial_level: float                 # level at the valuation date (INITIAL_LEVEL)
    final_level: float                   # level required at the end (FINAL_LEVEL)
    ratchets: dict = field(default_factory=dict)       # 'I'/'W' -> [RatchetTable]

    def _series(self, block, days, default, scaled):
        """Time series on the given days (later rows override earlier ones); scaled -> % of SCALER."""
        b = self.raw.get(block)
        out = np.full(len(days), float(default))
        if b is None:
            return out
        scale = _num(b.get("SCALER", 1.0)) if scaled else 1.0
        for _, r in b["rows"].iterrows():
            out[(days >= r["from"]) & (days <= r["to"])] = r["value"] * scale
        return out

    def _pivots(self, block, days, default):
        """SCALER * factor, linear between pivot dates, flat outside."""
        b = self.raw.get(block)
        if b is None or b["rows"].empty:
            return np.full(len(days), float(default))
        r = b["rows"].sort_values("date")
        x = (r["date"] - pd.Timestamp("1970-01-01")).dt.days.values
        return _num(b["SCALER"]) * np.interp((days - pd.Timestamp("1970-01-01")).days.values, x, r["factor"].values)

    def daily(self, days):
        """DataFrame indexed by day with every contract quantity used by the valuation."""
        days = pd.DatetimeIndex(days)
        df = pd.DataFrame(index=days)
        df["rate_I"] = self._series("INJECTION_TIME_DEPENDENCY_STOR", days, 0.0, True)
        df["rate_W"] = self._series("WITHDRAWAL_TIME_DEPENDENCY_STOR", days, 0.0, True)
        df["hub_I"] = self._series("INJECTION_TIME_DEPENDENCY_HUB", days, np.inf, True)
        df["hub_W"] = self._series("WITHDRAWAL_TIME_DEPENDENCY_HUB", days, np.inf, True)
        df["K0I"] = self._series("INJECTION_COST", days, 0.0, False)
        df["K0W"] = self._series("WITHDRAWAL_COST", days, 0.0, False)
        df["Smin"] = self._pivots("CAPACITY_MIN_CONSTRAINTS", days, 0.0)
        df["Smax"] = self._pivots("CAPACITY_MAX_CONSTRAINTS", days, self.ref_capacity)
        for side in ("I", "W"):                          # index of the ratchet table in force (-1 = none)
            ids = np.full(len(days), -1)
            for k, t in enumerate(self.ratchets.get(side, [])):
                ids[(days >= t.start) & (days <= t.end)] = k
            df["ratchet_" + side] = ids
        return df


def _ratchet_tables(block, ref):
    if block is None or block["rows"].empty:
        return []
    out = []
    for (a, b), g in block["rows"].groupby(["from", "to"], sort=True):
        g = g.sort_values("level", kind="stable")
        out.append(RatchetTable(a, b, g["level"].values * ref, g["factor"].values))
    return out


def load_contract(text):
    raw = parse_script(text)
    p = raw["header"].get("PERIOD")
    if not p:
        raise ValueError("script has no PERIOD line")
    a, b = p.split("-")
    cmax = raw.get("CAPACITY_MAX_CONSTRAINTS")
    if cmax is None or "SCALER" not in cmax:
        raise ValueError("CAPACITY_MAX_CONSTRAINTS with SCALER is required (reference capacity)")
    lv = raw.get("STORAGE_INITIAL_FINAL_LEVELS")
    if lv is None or "INITIAL_LEVEL" not in lv or "FINAL_LEVEL" not in lv:
        raise ValueError("STORAGE_INITIAL_FINAL_LEVELS with INITIAL_LEVEL and FINAL_LEVEL is required")
    ref = _num(cmax["SCALER"])
    c = Contract(raw=raw, start=_d(a), end=_d(b), ref_capacity=ref,
                 initial_level=_num(lv["INITIAL_LEVEL"]), final_level=_num(lv["FINAL_LEVEL"]))
    c.ratchets["I"] = _ratchet_tables(raw.get("INJECTION_CAPACITY_DEPENDENCY"), ref)
    c.ratchets["W"] = _ratchet_tables(raw.get("WITHDRAWAL_CAPACITY_DEPENDENCY"), ref)
    return c
