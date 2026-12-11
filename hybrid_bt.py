"""
Hybrid backtester v2 (hourly OHLC): range -> dynamic grid, trend -> previous-day-level sweep + pullback.

Changes vs the grid-only v1 (grid_bt.py)
  1. Regime switch with hysteresis: ER(96) + EMA20/50 direction; a new regime must persist 3 bars.
       RANGE  : ER96 <= er_lo            -> grid allowed
       UP/DOWN: ER96 >= er_hi + EMA dir  -> trend module
       NEUTRAL: otherwise                -> no new entries
  2. Early exit: if a trend regime starts while a grid is live, flatten the grid at the close
     instead of waiting for the hard stop at the range edge.
  3. Trend module (long shown, short mirrored):
       - break: price trades above the PREVIOUS DAY HIGH by > sweep*ATR  (the "sweep/run")
       - run  : extreme reaches >= run_min*ATR above that level
       - pullback entry: limit buy at level + pull*ATR (retest of the broken level)
       - SL   : level - sl_atr*ATR ;  TP1 = 1R (50%, then SL->breakeven) ; TP2 = tp2_R
       - time stop, one trade at a time, risk = trend_risk of equity
       - entry_mode="market" is the CONTROL: same exits, enters at market on trend start (no sweep logic)
  Fill model: bullish bar O->L->H->C, bearish O->H->L->C (neutral heuristic). Costs as v1.
"""
import sys
import numpy as np
import pandas as pd
import grid_bt as g1


def indicators2(df, er_n=96, adx_n=14):
    df = g1.indicators(df)
    c = df["close"]
    df["er_reg"] = (c - c.shift(er_n)).abs() / c.diff().abs().rolling(er_n).sum()
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    day = np.arange(len(df)) // 24
    dh = df["high"].groupby(day).max()
    dl = df["low"].groupby(day).min()
    df["pdh"] = pd.Series(day).map(dh.shift(1)).values
    df["pdl"] = pd.Series(day).map(dl.shift(1)).values
    # Wilder's ADX for trend-strength filtering
    h_, l_, cl = df["high"], df["low"], df["close"]
    up = h_.diff(); dn = -l_.diff()
    plus_dm = ((up > dn) & (up > 0)).astype(float) * up
    minus_dm = ((dn > up) & (dn > 0)).astype(float) * dn
    tr = np.maximum(h_ - l_, np.maximum((h_ - cl.shift(1)).abs(), (l_ - cl.shift(1)).abs()))
    atr_w = tr.ewm(alpha=1/adx_n, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/adx_n, adjust=False).mean() / atr_w
    minus_di = 100 * minus_dm.ewm(alpha=1/adx_n, adjust=False).mean() / atr_w
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    df["adx"] = dx.ewm(alpha=1/adx_n, adjust=False).mean()
    return df


def regime_series(df, er_lo=0.05, er_hi=0.12, confirm=3):
    er = df["er_reg"].values; c = df["close"].values
    e20 = df["ema20"].values; e50 = df["ema50"].values
    n = len(c)
    out = np.full(n, 2, dtype=int)  # 2 = neutral/unknown
    cur = 2; pend = 2; cnt = 0
    for i in range(n):
        if not np.isfinite(er[i]):
            out[i] = 2
            continue
        if er[i] >= er_hi and e20[i] > e50[i] and c[i] > e50[i]:
            raw = 1
        elif er[i] >= er_hi and e20[i] < e50[i] and c[i] < e50[i]:
            raw = -1
        elif er[i] <= er_lo:
            raw = 0
        else:
            raw = 2
        if raw == cur:
            pend = raw; cnt = 0
        else:
            if raw == pend:
                cnt += 1
            else:
                pend = raw; cnt = 1
            if cnt >= confirm:
                cur = raw; cnt = 0
        out[i] = cur
    return out


def backtest2(df, cap=10000.0, lev=10.0, util=0.5, grid_risk=0.005, trend_risk=0.01,
              use_grid=False, use_trend=True, entry_mode="pullback",
              nmin=5, nmax=8, atr_mult=6.0, min_spacing=0.0025,
              maker=0.0002, taker=0.0005, slip=0.0002, funding=0.0001, mmr=0.005,
              grid_cooldown=24, max_age=72, drift_frac=0.4,
              sweep=0.1, run_min=1.0, pull=0.35, sl_atr=1.3, tp2_R=3.0,
              setup_expiry=24, trend_cooldown=12, time_stop=120, early_exit=True,
              er_lo=0.08, er_hi=0.12, adx_threshold=25.0,
              confirmed_retest=False, volume_confirm=False, volume_mult=1.5):
    o = df["open"].values; hh = df["high"].values; ll = df["low"].values; cc = df["close"].values
    atr = df["atr"].values; ema = df["ema"].values; pdh = df["pdh"].values; pdl = df["pdl"].values
    adx = df["adx"].values if "adx" in df.columns else np.full(len(cc), np.nan)
    if volume_confirm and "volume" not in df.columns:
        raise ValueError("Volume confirmation requires real volume data")
    volume = df["volume"].values if volume_confirm else None
    volume_avg = df["volume"].shift(1).rolling(20).mean().values if volume_confirm else None
    reg = regime_series(df, er_lo, er_hi)
    n_bars = len(cc)
    warm = 150

    cash = cap
    pnl = {"grid": 0.0, "trend": 0.0}
    fees = 0.0
    grid = None
    cool_until = 0
    tpos = None          # trend position
    setup = None         # pending trend setup
    tcool = 0
    peak = cap; max_dd = 0.0
    st = dict(grid_rt=0, grid_stops=0, regime_exits=0, trend_trades=0, trend_wins=0,
              trend_stops=0, liq=False, bars_grid=0, bars_trend=0)
    eq_curve = np.empty(n_bars - warm)

    def book(mod, amt):
        nonlocal cash
        cash += amt
        pnl[mod] += amt

    def fee(mod, amt):
        nonlocal fees
        book(mod, -amt)
        fees += amt

    # ---------------------------------------------------------------- grid helpers
    def deploy(i, eq):
        nonlocal grid
        a = atr[i]
        if not np.isfinite(a):
            return
        c0 = cc[i]; W = atr_mult * a
        n = None
        for k in range(nmax, nmin - 1, -1):
            if (2 * W / k) / c0 >= min_spacing:
                n = k; break
        if n is None:
            return
        s = 2 * W / n
        nl = ns = n // 2
        if n % 2:
            if c0 > ema[i]: ns += 1
            else: nl += 1
        buf = max(a, 0.5 * s)
        stop_lo = c0 - nl * s - buf
        stop_hi = c0 + ns * s + buf
        if stop_lo <= 0:
            return
        ul = sum((c0 - k * s - stop_lo) / (c0 - k * s) for k in range(1, nl + 1))
        us = sum((stop_hi - (c0 + k * s)) / (c0 + k * s) for k in range(1, ns + 1))
        unit = max(ul, us) + max(nl, ns) * (taker + slip + maker)
        q = min(grid_risk * eq / unit, eq * lev * util / max(nl, ns))
        levels = []
        for k in range(1, nl + 1):
            levels.append(dict(side=1, p=c0 - k * s, tp=c0 - (k - 1) * s, st=0, q=q))
        for k in range(1, ns + 1):
            levels.append(dict(side=-1, p=c0 + k * s, tp=c0 + (k - 1) * s, st=0, q=q))
        grid = dict(center=c0, W=W, stop_lo=stop_lo, stop_hi=stop_hi, levels=levels, born=i)

    def flatten_grid(px_close):
        """close all open grid positions at a price with taker cost"""
        nonlocal grid
        for L in grid["levels"]:
            if L["st"] == 1:
                ex = px_close * (1 - slip) if L["side"] == 1 else px_close * (1 + slip)
                book("grid", L["side"] * (ex - L["entry"]) * L["qty"])
                fee("grid", taker * ex * L["qty"])
        grid = None

    # ---------------------------------------------------------------- main loop
    for i in range(warm, n_bars):
        op, hi, lo, cl = o[i], hh[i], ll[i], cc[i]
        if confirmed_retest and setup is not None and setup.get("confirmed_i") == i - 1 and tpos is None:
            side = setup["side"]
            fp = op * (1 + side * slip)
            R = side * (fp - setup["sl"])
            if R > 0 and cash > 0 and fp > 0:
                qty = min(trend_risk * cash / R, cash * lev * util / fp)
                tpos = dict(side=side, entry=fp, qty=qty, qty0=qty, sl=setup["sl"], R=R,
                            tp1=fp + side * R, tp2=fp + side * tp2_R * R, tp1_done=False, open_i=i)
                fee("trend", taker * fp * qty)
                st["trend_trades"] += 1
            setup = None
        phases = ("low", "high") if cl >= op else ("high", "low")
        for ph in phases:
            # ---------------- grid
            if grid is not None:
                for L in grid["levels"]:
                    if L["st"] == 0:
                        if ph == "low" and L["side"] == 1 and lo <= L["p"]:
                            fp = min(L["p"], op)
                        elif ph == "high" and L["side"] == -1 and hi >= L["p"]:
                            fp = max(L["p"], op)
                        else:
                            continue
                        L.update(st=1, entry=fp, qty=L["q"] / fp, ob=i)
                        fee("grid", maker * L["q"])
                if (ph == "low" and lo <= grid["stop_lo"]) or (ph == "high" and hi >= grid["stop_hi"]):
                    sp = min(op, grid["stop_lo"]) if ph == "low" else max(op, grid["stop_hi"])
                    flatten_grid(sp)
                    st["grid_stops"] += 1
                    cool_until = i + grid_cooldown * 2
                else:
                    for L in grid["levels"]:
                        if L["st"] == 1:
                            if (ph == "high" and L["side"] == 1 and hi >= L["tp"]) or \
                               (ph == "low" and L["side"] == -1 and lo <= L["tp"]):
                                book("grid", L["side"] * (L["tp"] - L["entry"]) * L["qty"])
                                fee("grid", maker * L["tp"] * L["qty"])
                                L["st"] = 0; st["grid_rt"] += 1
            # ---------------- trend: pending entry
            if setup is not None and setup["armed"] and tpos is None and not confirmed_retest:
                s_ = setup["side"]
                touched = (ph == "low" and s_ == 1 and lo <= setup["entry"]) or \
                          (ph == "high" and s_ == -1 and hi >= setup["entry"])
                if touched:
                    fp = min(setup["entry"], op) if s_ == 1 else max(setup["entry"], op)
                    R = abs(fp - setup["sl"])
                    if R > 0 and (fp - setup["sl"]) * s_ > 0:
                        eq_now = cash  # sized on realised equity at fill (grid unreal ignored)
                        qty = trend_risk * eq_now / R
                        qty = min(qty, eq_now * lev * util / fp)
                        tpos = dict(side=s_, entry=fp, qty=qty, qty0=qty, sl=setup["sl"], R=R,
                                    tp1=fp + s_ * 1.0 * R, tp2=fp + s_ * tp2_R * R, tp1_done=False,
                                    open_i=i)
                        fee("trend", maker * fp * qty)
                        st["trend_trades"] += 1
                    setup = None
            # ---------------- trend: manage open position
            if tpos is not None:
                s_ = tpos["side"]
                hit_sl = (ph == "low" and s_ == 1 and lo <= tpos["sl"]) or \
                         (ph == "high" and s_ == -1 and hi >= tpos["sl"])
                if hit_sl:
                    sp = min(op, tpos["sl"]) if s_ == 1 else max(op, tpos["sl"])
                    ex = sp * (1 - slip) if s_ == 1 else sp * (1 + slip)
                    book("trend", s_ * (ex - tpos["entry"]) * tpos["qty"])
                    fee("trend", taker * ex * tpos["qty"])
                    st["trend_stops"] += 1
                    tcool = i + trend_cooldown
                    tpos = None
                else:
                    if (ph == "high" and s_ == 1) or (ph == "low" and s_ == -1):
                        if not tpos["tp1_done"] and ((s_ == 1 and hi >= tpos["tp1"]) or (s_ == -1 and lo <= tpos["tp1"])):
                            part = tpos["qty0"] * 0.5
                            book("trend", s_ * (tpos["tp1"] - tpos["entry"]) * part)
                            fee("trend", maker * tpos["tp1"] * part)
                            tpos["qty"] -= part; tpos["tp1_done"] = True
                            tpos["sl"] = tpos["entry"]  # breakeven
                            st["trend_wins"] += 1
                        if tpos["tp1_done"] and ((s_ == 1 and hi >= tpos["tp2"]) or (s_ == -1 and lo <= tpos["tp2"])):
                            book("trend", s_ * (tpos["tp2"] - tpos["entry"]) * tpos["qty"])
                            fee("trend", maker * tpos["tp2"] * tpos["qty"])
                            tcool = i + trend_cooldown
                            tpos = None
        # ---------------- funding every 8h
        if i % 8 == 0:
            if grid is not None:
                for L in grid["levels"]:
                    if L["st"] == 1:
                        book("grid", -L["side"] * funding * L["entry"] * L["qty"])
            if tpos is not None:
                book("trend", -tpos["side"] * funding * tpos["entry"] * tpos["qty"])
        # ---------------- mark to market + liquidation
        unreal = 0.0; wl = 0.0; ws = 0.0; notional = 0.0
        pos = []
        if grid is not None:
            st["bars_grid"] += 1
            pos += [(L["side"], L["entry"], L["qty"]) for L in grid["levels"] if L["st"] == 1]
        if tpos is not None:
            st["bars_trend"] += 1
            pos.append((tpos["side"], tpos["entry"], tpos["qty"]))
        for side, ent, qty in pos:
            unreal += side * (cl - ent) * qty
            notional += cl * qty
            if side == 1: wl += (lo - cl) * qty
            else: ws += (cl - hi) * qty
        eq = cash + unreal
        if notional > 0 and eq + min(wl, ws) <= mmr * notional:
            st["liq"] = True
            eq_curve[i - warm:] = 0.0
            cash = 0.0
            break
        eq_curve[i - warm] = eq
        peak = max(peak, eq); max_dd = max(max_dd, (peak - eq) / peak)

        # ---------------- decisions at the close of bar i
        r = reg[i]
        if grid is not None:
            if early_exit and r in (1, -1):
                flatten_grid(cl); st["regime_exits"] += 1; cool_until = i + grid_cooldown
            elif all(L["st"] == 0 for L in grid["levels"]) and \
                    (i - grid["born"] >= max_age or abs(cl - grid["center"]) > drift_frac * grid["W"]):
                grid = None
        if use_grid and grid is None and r == 0 and i >= cool_until and i < n_bars - 1:
            deploy(i, eq)
        # time stop for trend position
        if tpos is not None and i - tpos["open_i"] >= time_stop:
            s_ = tpos["side"]
            ex = cl * (1 - slip) if s_ == 1 else cl * (1 + slip)
            book("trend", s_ * (ex - tpos["entry"]) * tpos["qty"])
            fee("trend", taker * ex * tpos["qty"])
            tcool = i + trend_cooldown
            tpos = None
        if use_trend:
            if r not in (1, -1):
                setup = None
            elif tpos is None and i >= tcool and np.isfinite(atr[i]) and np.isfinite(adx[i]) and adx[i] >= adx_threshold:
                s_ = r
                a = atr[i]
                lvl = pdh[i] if s_ == 1 else pdl[i]
                if entry_mode == "market":
                    if setup is None:
                        fp = cl * (1 + slip) if s_ == 1 else cl * (1 - slip)
                        sl = fp - s_ * (pull + sl_atr) * a
                        R = abs(fp - sl)
                        qty = min(trend_risk * eq / R, eq * lev * util / fp)
                        tpos = dict(side=s_, entry=fp, qty=qty, qty0=qty, sl=sl, R=R,
                                    tp1=fp + s_ * R, tp2=fp + s_ * tp2_R * R, tp1_done=False, open_i=i)
                        fee("trend", taker * fp * qty)
                        st["trend_trades"] += 1
                elif np.isfinite(lvl):
                    if setup is not None and setup["side"] != s_:
                        setup = None
                    if setup is None:
                        broke = (s_ == 1 and hi > lvl + sweep * a) or (s_ == -1 and lo < lvl - sweep * a)
                        if confirmed_retest:
                            broke = broke and s_ * (cl - lvl) > 0
                        if volume_confirm:
                            broke = broke and np.isfinite(volume_avg[i]) and volume_avg[i] > 0 and volume[i] >= volume_mult * volume_avg[i]
                        if broke:
                            setup = dict(side=s_, level=lvl, ext=hi if s_ == 1 else lo, born=i, armed=False)
                    if setup is not None:
                        setup["ext"] = max(setup["ext"], hi) if s_ == 1 else min(setup["ext"], lo)
                        ran = (s_ == 1 and setup["ext"] >= setup["level"] + run_min * a) or \
                              (s_ == -1 and setup["ext"] <= setup["level"] - run_min * a)
                        if ran and not setup["armed"]:
                            setup["armed"] = True
                            setup["armed_i"] = i
                            setup["entry"] = setup["level"] + s_ * pull * a
                            setup["sl"] = setup["level"] - s_ * sl_atr * a
                        invalid = (s_ == 1 and cl < setup["level"] - sl_atr * a) or \
                                  (s_ == -1 and cl > setup["level"] + sl_atr * a)
                        if invalid or i - setup["born"] > setup_expiry:
                            setup = None
                            tcool = i + 2
                        elif confirmed_retest and setup["armed"] and i > setup["armed_i"]:
                            touched = lo <= setup["entry"] if s_ == 1 else hi >= setup["entry"]
                            confirmed = s_ * (cl - setup["entry"]) > 0 and s_ * (cl - op) > 0
                            if touched and confirmed and i < n_bars - 1:
                                # Schedule next-bar market entry; never fill on the confirmation candle.
                                setup["confirmed_i"] = i
                                setup["sl"] = min(lo, setup["level"]) - 0.2 * a if s_ == 1 else max(hi, setup["level"]) + 0.2 * a

    # close anything left at last close
    if grid is not None and not st["liq"]:
        flatten_grid(cc[-1])
    if tpos is not None and not st["liq"]:
        s_ = tpos["side"]
        book("trend", s_ * (cc[-1] - tpos["entry"]) * tpos["qty"])
        fee("trend", taker * cc[-1] * tpos["qty"])
    final = 0.0 if st["liq"] else cash
    out = dict(final=final, ret=final / cap - 1, max_dd=max_dd, grid_pnl=pnl["grid"], trend_pnl=pnl["trend"],
               fees=fees, bh=cc[-1] / cc[warm] - 1)
    out.update(st)
    out["trend_winrate"] = (st["trend_wins"] / st["trend_trades"]) if st["trend_trades"] else np.nan
    out["equity"] = [float(x) for x in eq_curve[::24]]
    out["time_grid"] = st["bars_grid"] / (n_bars - warm)
    out["time_trend"] = st["bars_trend"] / (n_bars - warm)
    return out
