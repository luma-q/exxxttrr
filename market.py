"""
Market data, read from a folder of CSV files (French dates 'dd-mmm-yy', latin-1):
  forwards.csv       Date,Fwd           one row per delivery day, consecutive;
                                        Date = exercise date of that day (last business day before it).
                                        The delivery days are not in the file; they are rebuilt from the
                                        exercise dates alone (see _delivery_days).
  discount.csv       Date,DF            one row per delivery month, consecutive; Date = payment date
                                        (in the month after delivery)
  vol_lognormal.csv  Month,MonthlyVol,FwdVol   in %   (Month 'YYYY-MM')
  correlation.csv    Month,<m1>,<m2>,...       in %, one triangle is enough
"""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from periods import parse_fr_date, month_key


def _read(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is required")
    df = pd.read_csv(path, encoding="latin-1", dtype=str)
    df.columns = [c.strip() for c in df.columns]
    return df


def _delivery_days(exe):
    """
    Delivery day of every row of forwards.csv, from the exercise dates only.
    Rows sharing an exercise date e form a group (e.g. Fri -> Sat, Sun, Mon). Since e is a business day,
    the first day of every group but the first is delivered on e + 1. The first full group anchors the
    calendar; every other group start is then checked, so a wrong anchor cannot pass silently.
    """
    n = len(exe)
    starts = np.nonzero(np.r_[False, exe[1:] != exe[:-1]])[0]          # first row of groups 2, 3, ...
    k1 = starts[0] if len(starts) else 0
    d0 = exe[k1] + pd.Timedelta(days=1) - pd.Timedelta(days=int(k1))
    days = pd.date_range(d0, periods=n, freq="D")
    lag = (days - exe).days
    bad_start = [k for k in starts if days[k] != exe[k] + pd.Timedelta(days=1)]
    if bad_start or (lag < 1).any() or (lag > 7).any() or (np.diff(exe.asi8) < 0).any():
        raise ValueError("forwards.csv: exercise dates are not consistent with consecutive delivery days")
    return days


@dataclass
class MarketData:
    fwd: pd.Series        # price, indexed by delivery day
    expiry: pd.Series     # exercise date, indexed by delivery day
    df: pd.Series         # discount factor, indexed by delivery month 'YYYY-MM'
    vol_m: pd.Series      # monthly vol (fraction), by month
    vol_f: pd.Series      # forward vol (fraction), by month
    correl: pd.DataFrame  # correlation (fraction), symmetric, months x months

    @classmethod
    def load(cls, folder):
        f = _read(folder, "forwards.csv")
        exe = pd.DatetimeIndex([parse_fr_date(s) for s in f["Date"]])           # exercise dates
        days = _delivery_days(exe)                                               # delivery days
        fwd = pd.Series(f["Fwd"].astype(float).values, index=days)

        # discount: row = delivery month (payment month - 1)
        d = _read(folder, "discount.csv")
        months = [month_key(parse_fr_date(s) - pd.DateOffset(months=1)) for s in d["Date"]]
        df = pd.Series(d["DF"].astype(float).values, index=months)

        v = _read(folder, "vol_lognormal.csv").set_index("Month")
        c = _read(folder, "correlation.csv").set_index("Month").astype(float) / 100.0
        c = c.where(c.notna(), c.T)                      # fill the missing triangle
        return cls(fwd=fwd, expiry=pd.Series(exe, index=days), df=df,
                   vol_m=v["MonthlyVol"].astype(float) / 100.0, vol_f=v["FwdVol"].astype(float) / 100.0,
                   correl=c)

    # ---------------- lookups ----------------
    @staticmethod
    def _get(s, keys, name):
        miss = sorted(set(keys) - set(s.index))
        if miss:
            raise ValueError(f"{name}: missing {miss[:3]}{' ...' if len(miss) > 3 else ''}")
        return s.loc[list(keys)].values

    def forward(self, days):
        return self._get(self.fwd, days, "forwards.csv").astype(float)

    def expiry_of(self, days):
        return pd.DatetimeIndex(self._get(self.expiry, days, "forwards.csv"))

    def df_for_months(self, months):
        return self._get(self.df, months, "discount.csv").astype(float)

    def lognormal_vols(self, months):
        return (self._get(self.vol_m, months, "vol_lognormal.csv").astype(float),
                self._get(self.vol_f, months, "vol_lognormal.csv").astype(float))

    def correlation(self, months):
        self._get(self.correl, months, "correlation.csv")
        return self.correl.loc[months, months].values.astype(float)
