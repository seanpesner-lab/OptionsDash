#!/usr/bin/env python3
"""
backtest_improve.py - fixes for the leaks seen in the first month of live picks.

Rebuilds the daily top 10 with the live rules (backtest_sectors.candidates: same setups, tiers,
scores, liquidity, and the skip for stocks down 2 days in a row), then tests:

  Entry filters
    LIVE           as now
    NO REPEAT      skip a stock already picked in the previous 10 trading days
    SPY>20D        no new picks while SPY is below its 20-day average
    CALM VOL       skip stocks whose 20-day volatility is in the top 30% of their own past year
                   (calls are most expensive then and lose value as things calm down)
    combinations of the above

  Option choice (all exits use your plan: after RSI 70 sell when momentum fades, 8% stop, 20 days)
    CALL 45D ATM    like the live picks: ~45 days, strike at the stock price
    CALL 75D ITM    ~75 days, strike 5% below the stock price (higher delta, less time decay)
    STOCK           the stock itself, for reference

The call model now lets volatility move: each day it is re-priced with the stock's 20-day realized
volatility at that day (a stand-in for implied volatility), so a volatility drop after a selloff
shows up as a loss. Spreads and skew are still ignored. Uses the cached 5-year data.
"""
import math

import numpy as np
import pandas as pd

import backtest as bt
import backtest_filters as bf
import backtest_sectors as bsec

MAXD = 20


def option_path(closes, vols, entry, strike, dte):
    """Value / entry value - 1 at each close, re-priced with that day's volatility."""
    p0 = bt.bs_call(entry, strike, dte / 365, vols[0])
    if not p0 or p0 <= 0:
        return None
    return [bt.bs_call(s, strike, max(0.0, dte - (k + 1) * 7 / 5) / 365, v) / p0 - 1
            for k, (s, v) in enumerate(zip(closes, vols[1:]))]


def plan_exit(path, c, rsi, hist, macd, sig, e, entry):
    stop, hit70 = entry * 0.92, False
    for k in range(MAXD):
        d = e + k
        if c[d] < stop:
            return path[k], "stop", k + 1
        hit70 = hit70 or rsi[d] >= 70
        if hit70 and ((hist[d] < hist[d - 1] < hist[d - 2] and hist[d - 2] > 0) or (macd[d] < sig[d] and macd[d - 1] >= sig[d - 1])):
            return path[k], "momentum", k + 1
    return path[MAXD - 1], "time", MAXD


def main():
    ymap, data = bf.load("5y")
    spy_c = data["SPY"]["Close"].dropna()
    spy_ok = (spy_c > spy_c.rolling(20).mean())
    cands, frames, inds, vols, volrank = [], {}, {}, {}, {}
    for yt, t in ymap.items():
        try:
            df = data[yt].dropna(subset=["Close", "Open", "High", "Low", "Volume"])
        except KeyError:
            continue
        if len(df) < 300:
            continue
        cd, f = bsec.candidates(df)
        cd = cd[cd.index >= df.index[252]]
        if cd.empty:
            continue
        v = np.log(df["Close"]).diff().rolling(20).std() * math.sqrt(252)
        frames[t], inds[t], vols[t] = df, f, v.values
        vr = v.rolling(252, min_periods=120).rank(pct=True)
        cands.append(cd.assign(ticker=t, volrank=vr.reindex(cd.index).values, spy_ok=spy_ok.reindex(cd.index).fillna(False).values)
                     .rename_axis("date").reset_index())
    allc = pd.concat(cands)
    print(f"{len(allc)} candidate stock-days, {allc.date.nunique()} days, {allc.date.min().date()} to {allc.date.max().date()}\n")

    cache = {}

    def outcome(t, day):
        k = (t, day)
        if k in cache:
            return cache[k]
        df, f, v = frames[t], inds[t], vols[t]
        i = df.index.get_loc(day)
        e = i + 1
        if e + MAXD >= len(df) or np.isnan(v[i]) or v[i] <= 0:
            cache[k] = None
            return None
        o, c = df["Open"].values, df["Close"].values
        entry = o[e]
        vpath = np.nan_to_num(v[i:e + MAXD], nan=v[i])
        rsi, hist, macd, sig = (f[x].values for x in ("rsi", "hist", "macd", "sig"))
        r = {"ret20": c[e + MAXD - 1] / entry - 1}
        stock_path = [c[e + k] / entry - 1 for k in range(MAXD)]
        r["stock"], r["why"], r["days"] = plan_exit(stock_path, c, rsi, hist, macd, sig, e, entry)
        for name, strike, dte in (("call45", entry, 45), ("call75itm", entry * 0.95, 75)):
            p = option_path(c[e:e + MAXD], vpath, entry, strike, dte)
            r[name] = plan_exit(p, c, rsi, hist, macd, sig, e, entry)[0] if p else np.nan
        # the same 45-day call priced the old way (volatility held constant), for comparison
        p_const = option_path(c[e:e + MAXD], np.full(MAXD + 1, v[i]), entry, entry, 45)
        r["call45_constvol"] = plan_exit(p_const, c, rsi, hist, macd, sig, e, entry)[0] if p_const else np.nan
        cache[k] = r
        return r

    order = lambda g: g.sort_values(["tier", "score"], ascending=[True, False])
    variants = {
        "LIVE": dict(),
        "NO REPEAT": dict(no_repeat=True),
        "SPY>20D": dict(spy=True),
        "CALM VOL": dict(calm=True),
        "NO REPEAT + CALM VOL": dict(no_repeat=True, calm=True),
        "NO REPEAT + SPY>20D": dict(no_repeat=True, spy=True),
        "ALL THREE": dict(no_repeat=True, spy=True, calm=True),
    }
    pct = lambda x: f"{x * 100:+.1f}%"
    days_sorted = sorted(allc.date.unique())
    by_day = dict(tuple(allc.groupby("date")))
    results = {}
    for name, opt in variants.items():
        last_pick, picks = {}, []
        for di, d in enumerate(days_sorted):
            g = by_day[d]
            if opt.get("spy") and not g.spy_ok.iloc[0]:
                continue
            if opt.get("calm"):
                g = g[g.volrank < 0.7]
            if opt.get("no_repeat"):
                g = g[np.array([di - last_pick.get(t, -99) > 10 for t in g.ticker], dtype=bool)]
            chosen = order(g).head(10)
            for r in chosen.itertuples():
                last_pick[r.ticker] = di
                oc = outcome(r.ticker, d)
                if oc:
                    picks.append({**oc, "date": d, "ticker": r.ticker})
        results[name] = pd.DataFrame(picks)

    cols = [("stock", "stock (your exits)"), ("call45", "call 45d ATM"), ("call75itm", "call 75d 5% ITM")]
    print(f"{'':<22}{'picks':>7}{'repeat%':>9}{'stops':>7}" + "".join(f"{lab + ' avg':>22}{'med':>9}{'win':>6}" for _, lab in cols))
    for name, p in results.items():
        # share of picks whose stock was already picked within the previous 10 trading days
        pos = {d: i for i, d in enumerate(days_sorted)}
        p = p.assign(di=p.date.map(pos)).sort_values("di")
        p["gap"] = p.groupby("ticker").di.diff()
        rep_share = (p.gap <= 10).mean()
        results[name] = p
        line = f"{name:<22}{len(p):>7}{rep_share * 100:>8.0f}%{(p.why == 'stop').mean() * 100:>6.0f}%"
        for col, _ in cols:
            line += f"{pct(p[col].mean()):>22}{pct(p[col].median()):>9}{(p[col] > 0).mean() * 100:>5.0f}%"
        print(line)

    base = results["LIVE"]
    print("\nVs LIVE, per pick (standard errors; picks overlap in time, so rough):")
    for name, p in list(results.items())[1:]:
        out = []
        for col in ("stock", "call45", "call75itm"):
            se = math.sqrt(p[col].var() / len(p) + base[col].var() / len(base))
            out.append(f"{col} {pct(p[col].mean() - base[col].mean())} ({(p[col].mean() - base[col].mean()) / se:+.1f} SE)")
        print(f"  {name:<22} " + "   ".join(out))

    b = base.dropna(subset=["call45", "call45_constvol"])
    print(f"\nModel check, live picks: 45d call with volatility held constant {pct(b.call45_constvol.mean())} (median {pct(b.call45_constvol.median())})"
          f" vs volatility allowed to change {pct(b.call45.mean())} (median {pct(b.call45.median())})")
    for name in ("LIVE", "NO REPEAT + CALM VOL"):
        p = results[name].assign(year=lambda x: pd.to_datetime(x.date).dt.year)
        print(f"\n{name} by year, call 45d avg (median) / call 75d ITM avg (median) / stock avg (n):")
        for y, g in p.groupby("year"):
            print(f"  {y}  {pct(g.call45.mean())} ({pct(g.call45.median())})   {pct(g.call75itm.mean())} ({pct(g.call75itm.median())})   "
                  f"{pct(g.stock.mean())}   ({len(g)})")
    p = results["NO REPEAT + CALM VOL"]
    print(f"\nNO REPEAT + CALM VOL exits: {p.why.value_counts(normalize=True).round(2).to_dict()}")


if __name__ == "__main__":
    main()
