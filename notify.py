#!/usr/bin/env python3
"""
notify.py - email the top 10 call candidates from the latest scan.

Ranking (rule-based, from your own setups, not advice):
  Tier 1  Ready       REVERSAL TRIGGERED or TURNED
  Tier 2  Building    MOMENTUM TRIGGERED with the MACD histogram rising, or SQUEEZE
  Tier 3  Setting up  REVERSAL WATCH (oversold, selling fading), then MOMENTUM with histogram falling
  Within a tier, higher scanner score first. EARLY and AVOID are never included, and neither is
  any stock that closed lower two days in a row, whose 20-day volatility is in the top 30% of its
  past year (calls too expensive), or that was already picked in the previous 10 trading days
  (history/picks.csv). The last two came from backtest_improve.py and the first month of live picks.
  Earnings within 14 days are flagged, since implied volatility usually drops after the report.

Environment
  SMTP_USER, SMTP_PASSWORD   sending account (for Gmail, an app password)
  EMAIL_TO                   recipient(s), comma-separated
  SMTP_HOST, SMTP_PORT       default smtp.gmail.com, 465
  DASHBOARD_URL              link in the email

Usage
  python notify.py site/data/latest.json             # send
  python notify.py site/data/latest.json --dry-run   # write email.html instead of sending
"""
import argparse
import datetime as dt
import html
import json
import os
import smtplib
import ssl
import sys
from email.message import EmailMessage

TIERS = {
    ("REVERSAL", "TRIGGERED"): 1, ("REVERSAL", "TURNED"): 1,
    ("MOMENTUM", "TRIGGERED", True): 2, ("SQUEEZE", "WATCH"): 2,
    ("REVERSAL", "WATCH"): 3, ("MOMENTUM", "TRIGGERED", False): 3,
}
TIER_LABEL = {1: "Ready", 2: "Building", 3: "Setting up"}


MAX_VOL_RANK = 0.70       # skip when 20-day volatility is in the top 30% of the stock's past year
REPEAT_DAYS = 10          # skip stocks picked on any of the previous 10 pick days
PICKS_CSV = os.path.join("history", "picks.csv")


def tier(r):
    # Never recommend a call on a stock that has closed lower two days in a row.
    if r.get("down_2d"):
        return None
    # Nor when its volatility is unusually high for it: the calls cost too much (missing = not enough history).
    if r.get("vol_rank") is None or r["vol_rank"] >= MAX_VOL_RANK:
        return None
    if r["setup"] == "MOMENTUM":
        return TIERS.get(("MOMENTUM", r["status"], bool(r.get("hist_rising"))))
    return TIERS.get((r["setup"], r["status"]))


def earnings_days(r):
    e, b = r.get("next_earnings"), r.get("bar_date")
    if not e or not b:
        return None
    try:
        return (dt.date.fromisoformat(str(e)[:10]) - dt.date.fromisoformat(b)).days
    except ValueError:
        return None


def reason(r):
    s, st = r["setup"], r["status"]
    if s == "REVERSAL" and st == "TRIGGERED":
        return f"MACD crossed up in the last 2 days after RSI hit {r['rsi_min7']:.0f}; still {abs(r['vs_sma50_pct']):.1f}% below the 50-day."
    if s == "REVERSAL" and st == "TURNED":
        return f"Turned up 3-7 days ago from RSI {r['rsi_min7']:.0f}; still {abs(r['vs_sma50_pct']):.1f}% below the 50-day."
    if s == "REVERSAL":
        return f"Oversold (RSI low {r['rsi_min7']:.0f}), selling fading, MACD not crossed yet."
    if s == "MOMENTUM":
        return f"Pullback in an uptrend: RSI {r['rsi']:.0f}, {r['vs_sma50_pct']:.1f}% above the 50-day, histogram {'rising' if r.get('hist_rising') else 'falling'}."
    if s == "SQUEEZE":
        return f"Bollinger bands in the tightest 20% of 6 months, close near the 20-day high."
    return ""


def recent_picks(path=PICKS_CSV, days=REPEAT_DAYS, today=None):
    """Tickers picked on the last `days` pick days before today (today's own picks don't count)."""
    import csv
    from zoneinfo import ZoneInfo
    if not os.path.exists(path):
        return set()
    today = today or dt.datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("picked_on") and r["picked_on"] < today]
    keep = set(sorted({r["picked_on"] for r in rows})[-days:])
    return {r["ticker"] for r in rows if r["picked_on"] in keep}


def top10(rows, n=10, exclude=None):
    """The ranked picks. exclude: tickers to leave out; by default, the previous 10 pick days' picks."""
    exclude = recent_picks() if exclude is None else exclude
    cands = [r for r in rows if tier(r) and r["ticker"] not in exclude]
    cands.sort(key=lambda r: (tier(r), -(r.get("score") or 0)))
    return cands[:n]


def contract_line(c):
    exp = dt.date.fromisoformat(c["expiration"])
    s = (f"{exp:%b} {exp.day} {c['strike']:g}C: mid {c['mid']:.2f} (${c['cost']:,}), spread {c['spread_pct']:.1f}%, "
         f"delta {c['delta']:.2f}, needs {(c['move_pct'] or 0.0):+.1f}% by expiration")
    return s + (", expires after earnings" if c.get("after_earnings") else "")


PLAN_TEXT = ("Exit plan: once RSI reaches 70, sell when momentum fades (MACD histogram falls two days, "
             "or MACD crosses below its signal); sell if the stock closes 8% below entry; "
             "otherwise sell by the 20th trading day. Alerts for open picks appear at the top of this email.")


def exit_line(ticker, c, stop):
    """Your exit plan for a new pick: RSI 70 then momentum fade, an 8% stock stop, and a 20-day limit."""
    parts = ["after RSI hits 70, sell when momentum fades"]
    if stop:
        parts.append(f"stop if {ticker} closes below {stop:.2f} (-8%)")
    if c and c.get("sell_by"):
        sb = dt.date.fromisoformat(c["sell_by"])
        parts.append(f"sell by {sb:%a %b} {sb.day} at the latest")
    return "; ".join(parts)


REASON = {"momentum": "momentum faded after RSI reached 70", "stop": "stop hit (closed 8% below entry)",
          "time": "20-trading-day limit reached"}


def exit_alerts(perf):
    """(sell, watch, holding) lists from performance.json for picks still being held."""
    sell, watch, holding = [], [], 0
    for p in (perf or {}).get("picks", []):
        st = p.get("exit_state")
        if st == "sell":
            sell.append(p)
        elif st == "open" and (p.get("exit_day") or 0) >= 1:
            holding += 1
            if p.get("rsi70"):
                watch.append(p)
    return sell, watch, holding


def _days(dates):
    """'Nov 19' or 'Nov 19, 20, 24 and Dec 2' from ISO dates."""
    ds = sorted(dt.date.fromisoformat(d) for d in dates)
    parts, last_month = [], None
    for d in ds:
        parts.append(f"{d:%b} {d.day}" if d.month != last_month else str(d.day))
        last_month = d.month
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _span(vals, fmt):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    lo, hi = min(vals), max(vals)
    return fmt.format(lo) if round(lo, 1) == round(hi, 1) else f"{fmt.format(lo)} to {fmt.format(hi)}"


def alert_lines(perf):
    """One line per stock: picks of the same stock with the same signal are grouped."""
    sell, watch, holding = exit_alerts(perf)
    groups = {}
    for kind, items in (("SELL", sell), ("WATCH", watch)):
        for p in items:
            groups.setdefault((kind, p["ticker"], p.get("exit_reason") if kind == "SELL" else ""), []).append(p)
    out = []
    for (kind, ticker, reason), ps in groups.items():
        picked = f"picked {_days([p['picked_on'] for p in ps])}" + (f" ({len(ps)} picks)" if len(ps) > 1 else "")
        if kind == "SELL":
            stock = _span([p.get("stock_pct") for p in ps], "{:+.1f}%")
            call = _span([p.get("option_pct") for p in ps], "{:+.0f}%")
            moves = "; ".join(x for x in (f"Stock {stock}" if stock else "", f"call {call}" if call else "") if x)
            out.append(f"SELL {ticker}: {REASON.get(reason, 'exit')}. {picked[0].upper() + picked[1:]}." + (f" {moves}." if moves else ""))
        else:
            stop = _span([p.get("stop_price") for p in ps], "{:.2f}")
            out.append(f"WATCH {ticker}: RSI reached 70 (now {ps[0].get('rsi_now')}). Sell on the first close where momentum fades. "
                       f"{picked[0].upper() + picked[1:]}; stop {stop}.")
    if not out and holding:
        out.append(f"No exit signals. Holding {holding} open pick{'s' if holding != 1 else ''}.")
    return out


def build(data, url, options=None, perf=None):
    meta, picks = data.get("meta", {}), top10(data.get("rows", []))
    stocks = (options or {}).get("stocks", [])
    best = {s["ticker"]: (s.get("contracts") or [None])[0] for s in stocks}
    stops = {s["ticker"]: s.get("stop_price") for s in stocks}
    alerts = alert_lines(perf)
    bar = meta.get("bar_date") or "?"
    prov = meta.get("provisional")
    d = dt.date.fromisoformat(bar) if bar != "?" else None
    day = f"{d:%a %b} {d.day}" if d else bar
    subject = f"Top {len(picks)} call setups - {day}" + (" (intraday, provisional)" if prov else " close")

    # Plain text
    lines = []
    if alerts:
        lines += ["Exit alerts for your open picks:"] + [f"  {a}" for a in alerts] + [""]
    lines += [f"Top call setups from your S&P 500 scan, {'prices so far on' if prov else 'close of'} {bar}.", ""]
    for i, r in enumerate(picks, 1):
        ed = earnings_days(r)
        warn = f"  Earnings in {ed} days." if ed is not None and 0 <= ed <= 14 else ""
        lines.append(f"{i:>2}. {r['ticker']:<6} {TIER_LABEL[tier(r)]:<10} {r['setup'].title()} {r['status'].lower()}  "
                     f"close {r['close']:.2f}  RSI {r['rsi']:.1f}  score {r['score']:.1f}")
        lines.append(f"    {reason(r)}{warn}")
        if best.get(r["ticker"]):
            lines.append(f"    Best-fit call: {contract_line(best[r['ticker']])}")
            lines.append(f"    Exit plan: {exit_line(r['ticker'], best[r['ticker']], stops.get(r['ticker']))}")
    if not picks:
        lines.append("No stock fits a call setup today.")
    lines += ["", f"Dashboard: {url}", "",
              "Ranked by your scanner's rules: Ready (reversal triggered or turned), then Building (momentum, squeeze), "
              "then Setting up (oversold watch). Skipped: stocks down two days in a row, unusually volatile stocks "
              "(calls too expensive) and stocks already picked in the last 10 trading days. " + PLAN_TEXT + " "
              "Rule matches, not advice. Check the option chain, spread and earnings date before trading."]
    text = "\n".join(lines)

    # HTML
    e = html.escape
    rows_html = []
    for i, r in enumerate(picks, 1):
        ed = earnings_days(r)
        warn = (f'<div style="color:#a96a00;font-weight:600;margin-top:2px">Earnings in {ed} day{"s" if ed != 1 else ""}: IV usually drops after the report</div>'
                if ed is not None and 0 <= ed <= 14 else "")
        c = best.get(r["ticker"])
        if c:
            warn += (f'<div style="margin-top:4px;font:12px monospace;color:#14201b;background:#f0f4f2;border-radius:4px;padding:4px 6px">'
                     f'Best-fit call: {e(contract_line(c))}</div>'
                     f'<div style="margin-top:3px;font-size:12px;color:#3d4a44">Exit plan: '
                     f'{e(exit_line(r["ticker"], c, stops.get(r["ticker"])))}</div>')
        t = tier(r)
        badge ={1: "#1a7f37", 2: "#3756c8", 3: "#a96a00"}[t]
        rows_html.append(f"""
<tr>
  <td style="padding:10px 8px;border-top:1px solid #e3e8e5;color:#5b6a63;font:13px monospace;vertical-align:top">{i}</td>
  <td style="padding:10px 8px;border-top:1px solid #e3e8e5;vertical-align:top">
    <div style="font:600 16px monospace">{e(r['ticker'])}</div>
    <div style="font-size:12px;color:{badge};font-weight:600">{TIER_LABEL[t]}</div>
  </td>
  <td style="padding:10px 8px;border-top:1px solid #e3e8e5;vertical-align:top;font-size:13px;line-height:1.45">
    <div><b>{e(r['setup'].title())}</b> &middot; {e(r['status'].lower())}</div>
    <div style="color:#3d4a44">{e(reason(r))}</div>{warn}
  </td>
  <td style="padding:10px 8px;border-top:1px solid #e3e8e5;vertical-align:top;text-align:right;font:13px monospace;white-space:nowrap">
    {r['close']:.2f}<br><span style="color:#5b6a63">RSI {r['rsi']:.1f}</span><br><span style="color:#5b6a63">score {r['score']:.1f}</span>
  </td>
</tr>""")
    banner = ('<p style="background:#fff6e0;border:1px solid #f0d58a;border-radius:6px;padding:8px 12px;font-size:13px">'
              "Intraday run: these use today's prices so far and can change before the close.</p>") if prov else ""
    if alerts:
        colors = {"SELL": "#c2410c", "WATCH": "#a96a00"}
        items = ""
        for a in alerts:
            head, _, rest = a.partition(" ")
            if head in colors:
                items += f'<li style="margin:4px 0"><b style="color:{colors[head]}">{e(head)}</b> {e(rest)}</li>'
            else:
                items += f'<li style="margin:4px 0">{e(a)}</li>'
        banner = ('<div style="background:#fff;border:1px solid #e3e8e5;border-radius:8px;padding:10px 14px;margin:0 0 16px">'
                  '<div style="font-weight:600;font-size:14px;margin-bottom:4px">Exit alerts for your open picks</div>'
                  f'<ul style="margin:0;padding-left:18px;font-size:13px;line-height:1.45">{items}</ul></div>') + banner
    body = "".join(rows_html) or '<tr><td style="padding:12px;color:#5b6a63">No stock fits a call setup today.</td></tr>'
    html_doc = f"""<!doctype html><html><body style="margin:0;background:#f5f7f6;font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#14201b">
<div style="max-width:640px;margin:0 auto;padding:24px 16px">
  <h1 style="font-size:20px;margin:0 0 4px">Top {len(picks)} call setups</h1>
  <p style="margin:0 0 16px;color:#5b6a63;font-size:13px">S&amp;P 500 scan, {'prices so far on' if prov else 'close of'} {e(bar)} &middot; {meta.get('hits', 0)} stocks matched a setup</p>
  {banner}
  <table role="presentation" style="width:100%;border-collapse:collapse;background:#fff;border:1px solid #e3e8e5;border-radius:8px">{body}</table>
  <p style="margin:18px 0"><a href="{e(url)}" style="background:#0f766e;color:#fff;text-decoration:none;padding:9px 16px;border-radius:6px;font-size:14px;display:inline-block">Open the dashboard</a></p>
  <p style="font-size:12px;color:#5b6a63;line-height:1.5">Ranked by your scanner's rules: <b>Ready</b> (reversal triggered or turned), then <b>Building</b> (momentum with rising MACD histogram, squeeze), then <b>Setting up</b> (oversold, selling fading). Higher score first within each group. Skipped: stocks down two days in a row, stocks whose volatility is in the top 30% of their past year (calls too expensive), and stocks already picked in the last 10 trading days. {e(PLAN_TEXT)} These are rule matches, not advice. Check the option chain, bid-ask spread and earnings date before trading.</p>
</div></body></html>"""
    return subject, text, html_doc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--options", help="options.json from options_scan.py, to add the best-fit contract per stock")
    ap.add_argument("--performance", help="performance.json from track.py, for exit alerts on open picks")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    with open(args.json_path, encoding="utf-8") as fh:
        data = json.load(fh)
    options = perf = None
    if args.options and os.path.exists(args.options):
        with open(args.options, encoding="utf-8") as fh:
            options = json.load(fh)
    if args.performance and os.path.exists(args.performance):
        with open(args.performance, encoding="utf-8") as fh:
            perf = json.load(fh)
    url = os.environ.get("DASHBOARD_URL", "https://seanpesner-lab.github.io/OptionsDash/")
    subject, text, html_doc = build(data, url, options, perf)

    if args.dry_run:
        with open("email.html", "w", encoding="utf-8") as fh:
            fh.write(html_doc)
        print(subject)
        print(text)
        return

    user, pwd, to = os.environ.get("SMTP_USER"), os.environ.get("SMTP_PASSWORD"), os.environ.get("EMAIL_TO")
    if not (user and pwd and to):
        sys.exit("Set SMTP_USER, SMTP_PASSWORD and EMAIL_TO to send email.")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    msg.set_content(text)
    msg.add_alternative(html_doc, subtype="html")
    host, port = os.environ.get("SMTP_HOST", "smtp.gmail.com"), int(os.environ.get("SMTP_PORT", "465"))
    with smtplib.SMTP_SSL(host, port, context=ssl.create_default_context(), timeout=60) as s:
        s.login(user, pwd)
        s.send_message(msg)
    print(f"Sent: {subject}")


if __name__ == "__main__":
    main()
