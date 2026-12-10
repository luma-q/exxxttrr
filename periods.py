"""
Valuation grid: daily contract curves + market data -> periods.
(Renamed from calendar.py: that name shadows Python's standard 'calendar' module.)

Valued days: contract delivery days after the valuation date. The initial level is the stock at the end
of the valuation date, so the first decision is the first delivery day after it. A day whose exercise
date is the valuation date itself has T = 0 and is valued at intrinsic.

A new period starts on a day when
  * granularity is DAILY, or the day is inside the first `daily_months` delivery months, or
  * the delivery month changes, the day switches between working day and weekend, or a new ISO week starts, or
  * any daily quantity changes (price, rates, costs, bounds, ratchet table),
so every period has constant parameters.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

KEYS = ["F", "rate_I", "rate_W", "hub_I", "hub_W", "K0I", "K0W", "Smin", "Smax", "ratchet_I", "ratchet_W", "month"]


_FR = {"janv": 1, "févr": 2, "fevr": 2, "mars": 3, "avr": 4, "mai": 5, "juin": 6,
       "juil": 7, "août": 8, "aout": 8, "sept": 9, "oct": 10, "nov": 11, "déc": 12, "dec": 12}


def parse_fr_date(s):
    """'20-août-26' -> Timestamp(2026-08-20)."""
    d, m, y = str(s).strip().split("-")
    return pd.Timestamp(2000 + int(y), _FR[m.strip(".").lower()], int(d))


def parse_script_date(s):
    """'01APR24' -> Timestamp(2024-04-01)."""
    return pd.to_datetime(s, format="%d%b%y")


def month_key(d):
    return pd.Timestamp(d).strftime("%Y-%m")


def year_frac(a, b, basis):
    return (pd.DatetimeIndex(b) - pd.Timestamp(a)).days.values / basis


@dataclass
class Periods:
    table: pd.DataFrame        # one row per period
    months: list               # distinct delivery months 'YYYY-MM', in order
    daily: pd.DataFrame        # daily curves (index = day, column pid = period of the day)

    def __len__(self):
        return len(self.table)


def build_periods(contract, market, as_of, cfg, granularity=None):
    granularity = granularity or cfg.granularity
    days = pd.date_range(contract.start, contract.end, freq="D")
    days = days[days > as_of]                                     # past deliveries
    # FO matching: FO also drops the days already exercised at as_of (01-Jul for as_of 30-Jun)
    # days = days[market.expiry_of(days) > as_of]
    if len(days) == 0:
        raise ValueError("contract has no delivery day exercised after the valuation date")
    d = contract.daily(days)
    # FO matching: tiny flow cost found in the FO output
    # d["K0I"] += cfg.flow_cost
    # d["K0W"] += cfg.flow_cost
    d["F"] = market.forward(days)
    d["month"] = [month_key(x) for x in days]

    # ---------------- group days into periods ----------------
    new = np.ones(len(days), bool)
    if granularity == "DAILY+WEEKLY":
        first_month = pd.Period(days[0], "M")
        daily_zone = np.array([(pd.Period(x, "M") - first_month).n < cfg.daily_months for x in days])
        weekend = days.weekday >= 5
        week = days.isocalendar().week.values
        same = (weekend[1:] == weekend[:-1]) & (week[1:] == week[:-1]) & ~daily_zone[1:]
        for k in KEYS:
            v = d[k].values
            same &= v[1:] == v[:-1]
        new[1:] = ~same
    elif granularity != "DAILY":
        raise ValueError(f"granularity {granularity} not supported")
    d["pid"] = np.cumsum(new) - 1

    # ---------------- aggregate each period ----------------
    g = d.groupby("pid")
    t = pd.DataFrame({
        "start": d.index.to_series().groupby(d["pid"].values).first().values,
        "end": d.index.to_series().groupby(d["pid"].values).last().values,
        "days": g.size().values,
        "month": g["month"].first().values,
        "F": g["F"].first().values,
        "K0I": g["K0I"].first().values, "K0W": g["K0W"].first().values,
        "cap_I": g["rate_I"].sum().values, "cap_W": g["rate_W"].sum().values,     # MWh per period
        "hub_I": g["hub_I"].sum().values, "hub_W": g["hub_W"].sum().values,
        "Smin": g["Smin"].first().values, "Smax": g["Smax"].first().values,      # end-of-period level
        "ratchet_I": g["ratchet_I"].first().values, "ratchet_W": g["ratchet_W"].first().values,
    })
    t["DF"] = market.df_for_months(t["month"])
    t["expiry_date"] = market.expiry_of(t["start"])               # exercise date of the first day
    t["T"] = np.maximum(year_frac(as_of, t["expiry_date"], cfg.basis), 0.0)   # 0 if exercised at as_of
    t["CF_I"] = t.F + t.K0I                                       # cash flow per MWh injected (paid)
    t["CF_W"] = t.F - t.K0W                                       # cash flow per MWh withdrawn (received)
    months = list(dict.fromkeys(t["month"]))
    t["m"] = t["month"].map(months.index)
    return Periods(t, months, d)
