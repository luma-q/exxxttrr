"""
EXSTOR gas storage valuation - main script.
The model uses the deal script and the market files only; the FO comparison is kept below, commented out.

Each deal is a folder:
    <deal>/script.txt                 EXSTOR deal script (INITIAL_LEVEL / FINAL_LEVEL are used)
    <deal>/forwards.csv        Date,Fwd       (one row per delivery day, Date = exercise date)
    <deal>/discount.csv        Date,DF        (one row per delivery month, Date = payment date)
    <deal>/vol_lognormal.csv   Month,MonthlyVol,FwdVol
    <deal>/correlation.csv     Month,<m1>,<m2>,...
    <deal>/FO_*.xlsx                  FO workbook, only for the (commented) FO comparison
Run:  python main.py   ->  out/<deal>.xlsx
"""
# import glob                         # FO matching only
import os
import time

import numpy as np
import pandas as pd

import report
from config import Config
from contract import load_contract
from market import MarketData
from optimiser import build_and_solve
from periods import build_periods
from risk import compute_risk
from universe import build_universe, empty_universe





def value_deal(deal_dir, as_of, cfg):
    t0 = time.perf_counter()
    name = os.path.basename(os.path.normpath(deal_dir))

    # 1) inputs
    with open(os.path.join(deal_dir, "script.txt"), encoding="latin-1") as f:
        contract = load_contract(f.read())
    market = MarketData.load(deal_dir)
    S0 = contract.initial_level

    # 2) intrinsic on the daily grid (exact daily ratchets and bounds)
    p_day = build_periods(contract, market, as_of, cfg, "DAILY")
    intr = build_and_solve(p_day, empty_universe(), contract, cfg)
    periods, universe, sol, extrinsic = p_day, empty_universe(), intr, 0.0

    # 3) options on the coarser valuation grid; extrinsic = LP with options - LP without, same grid
    if cfg.include_options:
        periods = build_periods(contract, market, as_of, cfg)
        universe = build_universe(periods, market, as_of, cfg)
        sol = build_and_solve(periods, universe, contract, cfg)
        extrinsic = sol.mtm - build_and_solve(periods, empty_universe(), contract, cfg).mtm

    # 4) risk on the optimal basket
    risk = compute_risk(periods, universe, sol, cfg) if cfg.with_risk and len(universe) else None

    daily = report.daily_table(p_day, intr, S0)
    res = {"deal": name, "as_of": as_of, "levels": (S0, contract.final_level), "config": cfg.to_dict(),
           "mtm": intr.mtm + extrinsic, "intrinsic": intr.mtm,
           "periods": periods, "n_universe": len(universe),
           "options": universe.options["type"].value_counts().to_dict() if len(universe) else {},
           "daily": daily, "cash_flow": report.cash_flow_table(daily),
           "schedule": report.schedule_table(periods, sol, S0),
           "basket": report.basket_table(periods, universe, sol), "risk": risk,
           "lp": {"n_vars": sol.n_vars, "n_rows": sol.n_rows, "seconds": sol.seconds, "message": sol.message}}
    print(f"  done in {time.perf_counter() - t0:.1f}s")
    return res


# =========================================================================================
# FO MATCHING - COMPARISON WITH FO  ('Volatility Data' daily schedule and 'Cash Flow')
# Not used by the model. Uncomment this block and the call in main() to compare.
# =========================================================================================
# def _num(x):
#     return float(str(x).replace(" ", "").replace("\u202f", "").replace("\xa0", ""))
#
#
# def load_fo(path):
#     xl = pd.ExcelFile(path)
#     vol = next(s for s in xl.sheet_names if s.strip() == "Volatility Data")
#     v = pd.read_excel(xl, sheet_name=vol, header=None)
#     d = v.iloc[3:, [0, 4, 7, 9, 10]].dropna(subset=[0])
#     d.columns = ["day", "F", "DF", "q", "MtM"]
#     d["day"] = pd.to_datetime(d["day"])
#     d = d.set_index("day").astype(float)
#     c = pd.read_excel(xl, sheet_name="Cash Flow", header=None)
#     cf = pd.Series([_num(x) for x in c.iloc[1:, 1].dropna()],
#                    index=[pd.Timestamp(x).strftime("%Y-%m") for x in c.iloc[1:, 0].dropna()])
#     return d, cf, _num(c.iloc[0, 1])
#
#
# def compare_fo(res, fo_path):
#     d, cf, cf_total = load_fo(fo_path)
#     us = res["daily"].set_index("Day")
#     j = us.join(d, how="inner", rsuffix="_FO")
#     dq = (j.Withdrawal - j.Injection) - j.q          # FO Bought/sold > 0 = withdrawn
#     print(f"     FO compare ({os.path.basename(fo_path)}): days ours {len(us)} / FO {len(d)} / common {len(j)}")
#     print(f"       max |dF| {np.abs(j.Fwd - j.F).max():.2e}   max |dDF| {np.abs(j.DF - j.DF_FO).max():.2e}"
#           f"   max |dq| {np.abs(dq).max():,.2f} MWh   days |dq| > 1 MWh: {(np.abs(dq) > 1).sum()}")
#
#     c = res["cash_flow"]
#     ours = pd.Series(c.PV.values, index=c["Payment month"].values)
#     fo_daily = d.MtM.groupby((d.index.to_period("M") + 1).strftime("%Y-%m")).sum()
#     t = pd.DataFrame({"ours": ours, "FO Cash Flow": cf, "FO daily": fo_daily})
#     t["ours - CF"] = t.ours - t["FO Cash Flow"]
#     t["ours - daily"] = t.ours - t["FO daily"]
#     t.loc["TOTAL"] = [ours.sum(), cf_total, d.MtM.sum(), ours.sum() - cf_total, ours.sum() - d.MtM.sum()]
#     t.index.name = "payment month"
#     with pd.option_context("display.width", 200):
#         print(t.round(2).to_string())
#     return t


# =========================================================================================
# RUN
# =========================================================================================


def main(val_date, DEALS, OUT_DIR):
    np.seterr(all="ignore")
    CONFIG = Config()

    for deal_dir in DEALS:
        try:
            res = value_deal(deal_dir,  pd.Timestamp(val_date), CONFIG)
        except Exception as e:                       # one bad deal does not stop the others
            print(f"{deal_dir}: FAILED - {e}")
            continue
        print(report.summary_text(res))
        # FO matching:
        # fo = sorted(glob.glob(os.path.join(deal_dir, "FO_*.xlsx")))
        # res["fo_compare"] = compare_fo(res, fo[-1]) if fo else None
        path = os.path.join(OUT_DIR, f"{res['deal']}_at_{val_date}.xlsx")
        report.to_excel(res, path)
        print(f"     - output: {path}")


if __name__ == "__main__":
    val_date = "2026-06-30"                  # valuation date: deliveries exercised after this date are valued
    DEALS =[f"Data/{val_date}/{deal}" for deal in ["G12824884", "G34258907" , "G36700999"]] 
    OUT_DIR = "Results"
    main(val_date, DEALS, OUT_DIR)
