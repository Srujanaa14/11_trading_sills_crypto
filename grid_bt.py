"""
Dynamic neutral grid backtester (hourly OHLC).

Usage:
  python grid_bt.py                      # synthetic scenario suite
  python grid_bt.py candles.csv          # real data: columns open,high,low,close (1h bars, oldest first)

Design
  - WHERE : grid centred on the close at deployment; half-width W = atr_mult * ATR(14).
  - WHEN  : deploy only when Kaufman efficiency ratio (48h) < er_max (ranging market);
            re-centre when flat and (grid is old or price drifted from centre); cooldown after a stop.
  - HOW MANY: n in [5, 8], the largest n whose spacing still clears fees (spacing >= min_spacing).
              Odd n puts the extra level on the side toward the EMA50 (mean reversion).
  - HOW MUCH: equal notional per level, sized so that a full-side fill stopped at the SL loses risk_pct
              of equity, then capped by leverage: one-side notional <= equity * lev * util.
  - EXIT  : each level takes profit one spacing away (maker). Whole grid stops out beyond the range
            edge + buffer (taker + slippage). Liquidation is checked intrabar.
  - Fill model is pessimistic: a position opened in a bar cannot take profit in the same bar,
    and if the stop and a take-profit are both touched in one bar the stop wins.
"""
import sys
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- data
def gen_prices(kind, seed, years=2.0, p0=100.0, SPH=120):
    rng = np.random.default_rng(seed)
    H = int(24 * 365 * years)
    N = H * SPH
    df_t = 4
    eps = rng.standard_t(df_t, N) / np.sqrt(df_t / (df_t - 2))

    P = {  # sigma_h, mu_h, theta (mean reversion per hour)
        "R": (0.0045, 0.0, 0.04),
        "U": (0.0055, 0.0004, 0.0),
        "D": (0.0055, -0.0004, 0.0),
        "V": (0.0110, 0.0, 0.0),
        "RW": (0.0065, 0.0, 0.0),
        "TU": (0.0055, 0.00012, 0.0),
        "TD": (0.0055, -0.00012, 0.0),
    }
    mean_dur = {"R": 150, "U": 100, "D": 100, "V": 40}
    # regime path per hour
    reg = []
    if kind == "mixed":
        cur = "R"
        while len(reg) < H:
            d = max(8, int(rng.exponential(mean_dur[cur])))
            reg += [cur] * d
            cur = rng.choice(["R", "U", "D", "V"], p=[0.4, 0.25, 0.25, 0.1])
        reg = reg[:H]
    else:
        reg = [kind] * H

    logp = np.log(p0)
    anchor = logp
    closes = np.empty(N)
    prev = None
    for t in range(N):
        h = t // SPH
        r = reg[h]
        if r != prev:
            anchor = logp
            prev = r
        s, mu, th = P[r]
        logp += mu / SPH - th / SPH * (logp - anchor) + (s / SPH ** 0.5) * eps[t]
        closes[t] = logp
    cl = np.exp(closes).reshape(H, SPH)
    opn = np.empty(H)
    opn[0] = p0
    opn[1:] = cl[:-1, -1]
    allp = np.concatenate([opn[:, None], cl], axis=1)
    df = pd.DataFrame({"open": opn, "high": allp.max(1), "low": allp.min(1), "close": cl[:, -1]})
    df["regime"] = reg
    return df


def indicators(df):
    c, h, l = df["close"], df["high"], df["low"]
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    n = 48
    df["er"] = (c - c.shift(n)).abs() / c.diff().abs().rolling(n).sum()
    df["ema"] = c.ewm(span=50, adjust=False).mean()
    return df


# ----------------------------------------------------------------------------- engine
def backtest(df, cap=10000.0, lev=10.0, util=0.5, risk_pct=0.02, nmin=5, nmax=8,
             atr_mult=6.0, er_max=0.35, maker=0.0002, taker=0.0005, slip=0.0002,
             funding=0.0001, mmr=0.005, cooldown=24, max_age=72, drift_frac=0.4,
             min_spacing=0.0025, buf_mult=1.0):
    o = df["open"].values; hh = df["high"].values; ll = df["low"].values; cc = df["close"].values
    atr = df["atr"].values; er = df["er"].values; ema = df["ema"].values
    n_bars = len(cc)
    warm = 60

    cash = cap
    grid = None
    cool_until = 0
    peak = cap
    max_dd = 0.0
    rt = 0; stops = 0; liq = False; fees = 0.0
    bars_active = 0
    eff_lev = []
    cycles = []
    cyc_start_cash = None
    eq_curve = np.empty(n_bars - warm)

    def teardown(i):
        nonlocal grid, cyc_start_cash
        if cyc_start_cash is not None:
            cycles.append(cash - cyc_start_cash)
        grid = None
        cyc_start_cash = None

    def deploy(i, eq):
        nonlocal grid, cyc_start_cash
        a = atr[i]
        if not np.isfinite(a) or not np.isfinite(er[i]) or er[i] >= er_max:
            return
        c0 = cc[i]
        W = atr_mult * a
        n = None
        for k in range(nmax, nmin - 1, -1):
            if (2 * W / k) / c0 >= min_spacing:
                n = k
                break
        if n is None:
            return
        s = 2 * W / n
        nl = ns = n // 2
        if n % 2:
            if c0 > ema[i]:
                ns += 1
            else:
                nl += 1
        buf = max(buf_mult * a, 0.5 * s)
        stop_lo = c0 - nl * s - buf
        stop_hi = c0 + ns * s + buf
        if stop_lo <= 0:
            return
        ul = sum((c0 - k * s - stop_lo) / (c0 - k * s) for k in range(1, nl + 1))
        us = sum((stop_hi - (c0 + k * s)) / (c0 + k * s) for k in range(1, ns + 1))
        unit = max(ul, us) + max(nl, ns) * (taker + slip + maker)
        q_risk = risk_pct * eq / unit
        q_lev = eq * lev * util / max(nl, ns)
        q = min(q_risk, q_lev)
        levels = []
        for k in range(1, nl + 1):
            levels.append(dict(side=1, p=c0 - k * s, tp=c0 - (k - 1) * s, st=0, q=q))
        for k in range(1, ns + 1):
            levels.append(dict(side=-1, p=c0 + k * s, tp=c0 + (k - 1) * s, st=0, q=q))
        grid = dict(center=c0, W=W, stop_lo=stop_lo, stop_hi=stop_hi, levels=levels, born=i, s=s)
        cyc_start_cash = cash
        eff_lev.append(q * max(nl, ns) / eq)

    for i in range(warm, n_bars):
        op, hi, lo, cl = o[i], hh[i], ll[i], cc[i]
        if grid is not None:
            bars_active += 1
            # intrabar order heuristic: bullish bar O->L->H->C, bearish bar O->H->L->C
            phases = ("low", "high") if cl >= op else ("high", "low")
            stopped = False
            for ph in phases:
                # entries touched by this extreme
                for L in grid["levels"]:
                    if L["st"] == 0:
                        if ph == "low" and L["side"] == 1 and lo <= L["p"]:
                            fp = min(L["p"], op)
                        elif ph == "high" and L["side"] == -1 and hi >= L["p"]:
                            fp = max(L["p"], op)
                        else:
                            continue
                        L.update(st=1, entry=fp, qty=L["q"] / fp, ob=i)
                        f = maker * L["q"]; cash -= f; fees += f
                # stop on this extreme
                if (ph == "low" and lo <= grid["stop_lo"]) or (ph == "high" and hi >= grid["stop_hi"]):
                    sp = min(op, grid["stop_lo"]) if ph == "low" else max(op, grid["stop_hi"])
                    for L in grid["levels"]:
                        if L["st"] == 1:
                            ex = sp * (1 - slip) if L["side"] == 1 else sp * (1 + slip)
                            cash += L["side"] * (ex - L["entry"]) * L["qty"]
                            f = taker * ex * L["qty"]; cash -= f; fees += f
                    stops += 1
                    teardown(i)
                    cool_until = i + cooldown
                    stopped = True
                    break
                # take profits reached by this extreme
                for L in grid["levels"]:
                    if L["st"] == 1:
                        if (ph == "high" and L["side"] == 1 and hi >= L["tp"]) or \
                           (ph == "low" and L["side"] == -1 and lo <= L["tp"]):
                            cash += L["side"] * (L["tp"] - L["entry"]) * L["qty"]
                            f = maker * L["tp"] * L["qty"]; cash -= f; fees += f
                            L["st"] = 0; rt += 1
        # funding every 8h: longs pay, shorts receive
        if grid is not None and i % 8 == 0:
            for L in grid["levels"]:
                if L["st"] == 1:
                    cash -= L["side"] * funding * L["entry"] * L["qty"]
        # mark to market + liquidation check
        unreal = 0.0; worst_long = 0.0; worst_short = 0.0; notional = 0.0
        if grid is not None:
            for L in grid["levels"]:
                if L["st"] == 1:
                    unreal += L["side"] * (cl - L["entry"]) * L["qty"]
                    notional += cl * L["qty"]
                    if L["side"] == 1:
                        worst_long += (lo - L["entry"]) * L["qty"] - L["side"] * (cl - L["entry"]) * L["qty"]
                    else:
                        worst_short += (L["entry"] - hi) * L["qty"] - L["side"] * (cl - L["entry"]) * L["qty"]
        eq = cash + unreal
        eq_worst = eq + min(worst_long, worst_short)
        if grid is not None and notional > 0 and eq_worst <= mmr * notional:
            liq = True
            cash = max(0.0, 0.0)
            eq = 0.0
            eq_curve[i - warm:] = 0.0
            break
        eq_curve[i - warm] = eq
        peak = max(peak, eq)
        max_dd = max(max_dd, (peak - eq) / peak)
        # rebalance when flat
        if grid is not None and all(L["st"] == 0 for L in grid["levels"]):
            if i - grid["born"] >= max_age or abs(cl - grid["center"]) > drift_frac * grid["W"]:
                teardown(i)
        if grid is None and i >= cool_until and i < n_bars - 1:
            deploy(i, eq)

    # close anything still open at the last close
    if grid is not None and not liq:
        for L in grid["levels"]:
            if L["st"] == 1:
                cash += L["side"] * (cc[-1] - L["entry"]) * L["qty"] - taker * cc[-1] * L["qty"]
        teardown(n_bars - 1)
    final = 0.0 if liq else cash
    return dict(final=final, ret=final / cap - 1, max_dd=max_dd, round_trips=rt, stops=stops,
                liquidated=liq, fees=fees, time_active=bars_active / (n_bars - warm),
                eff_lev=float(np.mean(eff_lev)) if eff_lev else 0.0,
                bh=cc[-1] / cc[warm] - 1)


# ----------------------------------------------------------------------------- runner
SCENARIOS = [("mixed regimes", "mixed", 10, 2.0), ("random walk", "RW", 8, 1.0),
             ("pure range", "R", 8, 1.0), ("strong uptrend", "TU", 8, 1.0),
             ("strong downtrend", "TD", 8, 1.0)]
CONFIGS = {
    "base (risk 2%, regime filter)": dict(),
    "no regime filter": dict(er_max=9.9),
    "aggressive (risk 5%)": dict(risk_pct=0.05),
}

def main():
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1]); df.columns = [x.lower() for x in df.columns]
        df = indicators(df[["open", "high", "low", "close"]].astype(float).reset_index(drop=True))
        for name, kw in CONFIGS.items():
            print(name, backtest(df, **kw))
        return
    rows = []
    for sname, kind, nseeds, yrs in SCENARIOS:
        data = [indicators(gen_prices(kind, 1000 + s, yrs)) for s in range(nseeds)]
        for cname, kw in CONFIGS.items():
            res = [backtest(d, **kw) for d in data]
            r = pd.DataFrame(res)
            rows.append(dict(scenario=sname, config=cname, runs=nseeds,
                             ret_med=r.ret.median(), ret_min=r.ret.min(), ret_max=r.ret.max(),
                             dd_med=r.max_dd.median(), dd_max=r.max_dd.max(),
                             rt=r.round_trips.median(), stops=r.stops.median(),
                             liq=int(r.liquidated.sum()), lev=r.eff_lev.mean(),
                             active=r.time_active.mean(), bh_med=r.bh.median()))
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(out.round(3).to_string(index=False))
    out.to_csv("grid_results.csv", index=False)

if __name__ == "__main__":
    main()
