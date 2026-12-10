"""Outputs: result tables, Excel workbook, text summary."""
import numpy as np
import pandas as pd


def schedule_table(periods, sol, S0):
    """One row per period of the LP grid."""
    t = periods.table
    s = t[["start", "end", "days", "month", "F", "DF", "CF_I", "CF_W", "cap_I", "cap_W", "Smin", "Smax"]].copy()
    s["I"], s["W"] = sol.I, sol.W
    s["level"] = S0 + np.cumsum(sol.I - sol.W)
    s["SLB"], s["SUB"] = sol.SLB, sol.SUB
    s["PV_firm"] = t.DF.values * (sol.W * t.CF_W.values - sol.I * t.CF_I.values)
    return s


def daily_table(periods, sol, S0):
    """One row per delivery day: flows (MWh), PV of the firm flows, end-of-day level."""
    t, d = periods.table, periods.daily
    pid = d["pid"].values
    n = t.days.values[pid]
    inj, wdr = sol.I[pid] / n, sol.W[pid] / n          # flows split evenly over the days of a period
    out = pd.DataFrame({"Day": d.index, "Month": d["month"].values, "Fwd": d["F"].values,
                        "Inj cost": d["K0I"].values, "Wdr cost": d["K0W"].values, "DF": t.DF.values[pid],
                        "Injection": inj, "Withdrawal": wdr})
    out["PV"] = out.DF * (wdr * (out.Fwd - out["Wdr cost"]) - inj * (out.Fwd + out["Inj cost"]))
    out["Delta"] = out.DF * (wdr - inj)
    out["Level"] = S0 + np.cumsum(inj - wdr)
    return out


def cash_flow_table(daily):
    """PV per delivery month (paid in the following month, see discount.csv)."""
    m = daily.groupby("Month")["PV"].sum()
    return pd.DataFrame({"Delivery month": m.index,
                         "Payment month": [(pd.Period(k, "M") + 1).strftime("%Y-%m") for k in m.index],
                         "PV": m.values})


def basket_table(periods, universe, sol, tol=1e-6):
    if len(universe) == 0:
        return pd.DataFrame()
    t = periods.table
    o = universe.options.copy()
    o["quantity"] = sol.O
    o = o[o.quantity > tol].copy()
    for k, c in (("1", "i"), ("2", "j")):
        o["start" + k] = t.start.values[o[c].astype(int)]
        o["end" + k] = t.end.values[o[c].astype(int)]
    o["PV"] = o.quantity * o.value
    o["intrinsic_PV"] = o.quantity * np.maximum(o.moneyness, 0)
    return o[["type", "start1", "end1", "start2", "end2", "quantity", "value", "moneyness",
              "prob", "T", "PV", "intrinsic_PV"]].reset_index(drop=True)


def summary_text(res):
    lp = res["lp"]
    return "\n".join([
        f"== Deal {res['deal']}  as of {res['as_of'].date()} | levels {res['levels'][0]:,.2f} -> {res['levels'][1]:,.2f} ==",
        f"     Periods {len(res['periods'])} from {res['periods'].table.start.iloc[0].date()}"
        f" to {res['periods'].table.end.iloc[-1].date()} | options in universe {res['n_universe']} {res['options']}"
        f" | held {len(res['basket'])}",
        f"     LP: {lp['n_vars']:,} variables, {lp['n_rows']:,} rows, {lp['seconds']:.2f}s, {lp['message']}",
        f"     - MtM        {res['mtm']:>18,.2f}",
        f"         -- intrinsic  {res['intrinsic']:>18,.2f}",
        f"         -- extrinsic  {res['mtm'] - res['intrinsic']:>18,.2f}"])


def to_excel(res, path):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        pd.DataFrame({"TOTAL VALUATION": [res["mtm"]], "INTRINSIC VALUATION": [res["intrinsic"]],
                      "EXTRINSIC VALUATION": [res["mtm"] - res["intrinsic"]]}
                     ).to_excel(xw, sheet_name="IntrinsicExtrinsic", index=False)
        cf = res["cash_flow"]
        pd.concat([pd.DataFrame({"Delivery month": ["Total"], "Payment month": [""], "PV": [cf.PV.sum()]}), cf]
                  ).to_excel(xw, sheet_name="Cash Flow", index=False)
        res["daily"].to_excel(xw, sheet_name="Daily intrinsic", index=False)
        res["schedule"].to_excel(xw, sheet_name="Schedule", index=False)
        if len(res["basket"]):
            res["basket"].to_excel(xw, sheet_name="Basket", index=False)
        r = res.get("risk")
        if r:
            r["delta"].to_excel(xw, sheet_name="Delta", index=False)
            r["gamma"].to_excel(xw, sheet_name="Gamma")
            r["vega"].to_excel(xw, sheet_name="Vega", index=False)
            r["zero_coupon"].to_excel(xw, sheet_name="ZeroCoupon", index=False)
            pd.DataFrame({"item": ["option value", "correlation vega", "theta 1d"],
                          "value": [r["option_value"], r["correl_vega"], r["theta_1d"]]}
                         ).to_excel(xw, sheet_name="Greeks", index=False)
        if res.get("fo_compare") is not None:
            res["fo_compare"].to_excel(xw, sheet_name="FO compare")
        pd.DataFrame([("as_of", res["as_of"].date()), ("initial_level", res["levels"][0]),
                      ("final_level", res["levels"][1])] + list(res["config"].items()),
                     columns=["setting", "value"]).to_excel(xw, sheet_name="Config", index=False)
