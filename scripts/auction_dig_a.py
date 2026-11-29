"""打板腿入场竞价 gap 分档再验证 (选题 A)

目标 (issue #65-A): 复现并再验证我方 660 笔入场门槛表, 并回答
"哪个 gap 门槛最赚钱" (年化最大 / 回撤合理)。

口径与 fbp_tpsl_grid.py (PR #62) 完全一致:
- 信号: 昨首板 & 回调-5~3% & 缩量(<5日均×0.8) & 温和(-3~3%) & 评分>=12 & 连续交易10日
- 执行: 次日开盘买(入场日 gap = open/前收-1) / T+1 买日禁卖 / TP +4% 冲高卖 / SL -2%(盘中或收盘判)
  / 涨停骑乘 / 最长 8 日; 分钟线 min_bars_cache.json (2022-08~)
- 资金: 日级NAV + 槽位K2 + 现金约束 (持仓按成本计价, 与基线同口径)
- 复现对照 (声称): 高开1-3% 胜率62.1% / 平开 胜率56.6% / 低开-3~-1% 均笔+2.55% / 高开>6% 禁买
"""
import glob, json, os, sys, time
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA_DIR = r"D:\tsp-data\kline_daily_enriched"
MIN_CACHE = r"C:\Users\j6752\.dsh\superagent-tools\min_bars_cache.json"
OUT_DIR = r"output\auction_dig"
D0, D1 = "2021-01-01", "2026-07-13"
START = pd.Timestamp("2022-08-01")
GATE = 12
MAXD = 8
K = 2
TP, SL = 0.04, -0.02

t0 = time.time()


def load_daily():
    cache_path = os.path.join(OUT_DIR, "pivots_cache.pkl")
    if os.path.exists(cache_path):
        print("读取 pivots 缓存:", cache_path, flush=True)
        c = pd.read_pickle(cache_path)
        return c["close"], c["open"], c["vol"]
    frames = []
    for p in sorted(glob.glob(DATA_DIR + r"\date=*")):
        d = p.split("date=")[1]
        if d < D0 or d > D1:
            continue
        f = glob.glob(p + r"\*.parquet")
        if f:
            frames.append(pq.read_table(
                f[0], columns=["symbol", "date", "open", "close", "volume"]).to_pandas())
    raw = pd.concat(frames, ignore_index=True)
    close = raw.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    openp = raw.pivot_table(index="date", columns="symbol", values="open", aggfunc="first")
    vol = raw.pivot_table(index="date", columns="symbol", values="volume", aggfunc="sum")
    for df in (close, openp, vol):
        df.index = pd.to_datetime(df.index)
    return close, openp, vol


def make_mask(close, openp, vol):
    """信号掩码 (与 fbp_tpsl_grid 一致)"""
    chg = close.ffill().pct_change(fill_method=None)
    first_board = (chg.shift(1) >= 0.098) & (chg.shift(2) < 0.098) \
        & (openp.shift(1) < close.shift(1))
    pullback = (chg < 0.098) & (chg >= -0.05) & (chg <= 0.03)
    v5 = vol.rolling(5).mean()
    shrink = vol < v5 * 0.8
    mild = (chg >= -0.03) & (chg <= 0.03)
    lu_mkt = (chg >= 0.098).sum(axis=1)
    lu_ma5 = lu_mkt.rolling(5).mean()
    emo = pd.Series(1.0, index=close.index)
    emo[lu_ma5 >= 30] = 4.0
    emo[(lu_ma5 >= 15) & (lu_ma5 < 30)] = 3.0
    emo[(lu_ma5 >= 8) & (lu_ma5 < 15)] = 2.0
    hot = pd.Series(1.0, index=close.index)
    hot[lu_mkt >= 60] = 3.0
    hot[(lu_mkt >= 30) & (lu_mkt < 60)] = 2.0
    score = shrink.astype(float) * 4 + mild.astype(float) * 4
    score = score.add(emo, axis=0).add(hot, axis=0)
    trading = vol.notna() & (vol > 0)
    cont = trading.rolling(10).min().astype(bool)
    sig = first_board & pullback & (score >= GATE) & cont & trading
    return chg, sig


def main():
    close, openp, vol = load_daily()
    chg, sig = make_mask(close, openp, vol)
    dates = list(close.index)
    start_i = next(i for i, d in enumerate(dates) if d >= START)
    years = (dates[-1] - START).days / 365.25
    cache = json.load(open(MIN_CACHE, encoding="utf-8"))

    def get_min(code, date):
        return cache.get(f"{code}|{date}", [])

    # 构建信号: 入场日(T+1)开盘价 + gap
    sigs = []
    for i in range(start_i, len(dates) - 1):
        s = sig.iloc[i]
        s = s[s]
        if s.empty:
            continue
        for c_ in s.index:
            e = openp.iloc[i + 1][c_]
            if pd.isna(e) or e <= 0:
                continue
            g = e / close.iloc[i][c_] - 1
            sigs.append({"code": str(c_).replace(".SH", "").replace(".SZ", ""),
                         "full": str(c_), "entry": float(e), "start_i": i + 1,
                         "gap": g})

    # 预取持仓期数据 (与 fbp_tpsl_grid 一致)
    for sg in sigs:
        i = sg["start_i"]
        days = []
        for k in range(1, MAXD + 1):
            j = i + k
            if j >= len(dates):
                break
            c_day = close.iloc[j][sg["full"]]
            if pd.isna(c_day):
                continue
            o_day = openp.iloc[j][sg["full"]]
            chg_day = chg.iloc[j][sg["full"]]
            if pd.isna(o_day) or o_day <= 0:
                continue
            days.append({"j": j, "o": float(o_day), "c": float(c_day),
                         "chg": None if pd.isna(chg_day) else float(chg_day),
                         "bars": get_min(sg["code"], str(dates[j].date()))})
        sg["days"] = days

    def simulate_one(sg, tp=TP, sl=SL):
        i = sg["start_i"]
        entry = sg["entry"]
        sl_ref = entry * (1 + sl)
        for k, d in enumerate(sg["days"], start=1):
            o, c, chgd, bars = d["o"], d["c"], d["chg"], d["bars"]
            if chgd is not None and chgd >= 0.098:
                continue
            hit = None
            if bars:
                for p in bars:
                    if p >= d["o"] * (1 + tp):
                        hit = tp
                        break
                    if p <= sl_ref:
                        hit = sl
                        break
            if hit is not None:
                return (i, d["j"], hit)
            if c / entry - 1 <= sl:
                return (i, d["j"], sl)
            if k == MAXD:
                return (i, d["j"], c / entry - 1)
        return None

    rets = [(sg["gap"], r[2]) for sg in sigs if (r := simulate_one(sg)) is not None]
    print(f"评分门槛{GATE}: 信号 {len(sigs)} 笔, 可模拟 {len(rets)} 笔 "
          f"(基线声称 661 信号), 用时 {time.time()-t0:.0f}s\n", flush=True)
    gdf = pd.DataFrame(rets, columns=["gap", "ret"])

    bins = [(-0.15, -0.03, "低开<-3%", None),
            (-0.03, -0.01, "低开-3~-1%", "均笔+2.55%"),
            (-0.01, 0.01, "平开±1%", "胜率56.6%"),
            (0.01, 0.03, "高开1-3%", "胜率62.1%"),
            (0.03, 0.06, "高开3-6%", None),
            (0.06, 0.15, "高开>6%", "禁买")]

    print("=== 复现表: 入场日竞价gap分档 × 交易结果 (TP4/SL2) ===")
    rows = []
    for lo, hi, lab, claim in bins:
        sub = gdf[(gdf.gap >= lo) & (gdf.gap < hi)]
        if len(sub) < 10:
            continue
        wr = (sub.ret > 0).mean() * 100
        avg = sub.ret.mean() * 100
        rows.append({"label": lab, "n": len(sub), "wr": wr, "avg": avg,
                     "claim": claim})
        print(f"  {lab:<12} n={len(sub):<4} 胜率 {wr:5.1f}% 均笔 {avg:+5.2f}%"
              + (f"  声称 {claim}" if claim else ""))
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "a_gap_bins.csv"),
                              index=False, encoding="utf-8-sig")

    # ===== 门槛组合的日级NAV对比 (哪个gap门槛最赚钱) =====
    def portfolio(trades):
        cash = 1.0
        pos = {}
        nav = []
        fills = 0
        tq = sorted(trades, key=lambda x: x[0])
        for i in range(start_i, len(dates)):
            for tid in list(pos.keys()):
                _, xj, r, _ = pos[tid]
                if i >= xj:
                    cash += (1.0 / K) * (1 + r)
                    fills += 1
                    del pos[tid]
            while tq and tq[0][0] <= i:
                t = tq.pop(0)
                if t[0] == i and len(pos) < K and cash >= 1.0 / K:
                    cash -= 1.0 / K
                    pos[id(t)] = t
            nav.append(cash + (1.0 / K) * len(pos))
        nav = np.array(nav)
        dd = (nav / np.maximum.accumulate(nav) - 1).min()
        ann = nav[-1] ** (1 / years) - 1
        return ann, dd, fills, nav

    # 每笔交易携带 gap, 供门槛过滤
    trades_gap = []
    for sg in sigs:
        r = simulate_one(sg)
        if r is not None:
            trades_gap.append((sg["start_i"], r[1], r[2], sg["gap"]))
    gates = [("全部(基线)", None),
             ("gap<=6%(禁一字)", lambda g: g <= 0.06),
             ("gap<=3%(原可买)", lambda g: g <= 0.03),
             ("gap>=-3%(去深低开)", lambda g: g >= -0.03),
             ("-3%~6%", lambda g: -0.03 <= g <= 0.06),
             ("-3%~3%", lambda g: -0.03 <= g <= 0.03),
             ("-1%~3%", lambda g: -0.01 <= g <= 0.03),
             ("1%~6%(仅高开)", lambda g: 0.01 <= g <= 0.06),
             ("1%~3%(62.1%档)", lambda g: 0.01 <= g <= 0.03),
             ("gap<=1%(低平开)", lambda g: g <= 0.01)]
    print("\n=== 门槛组合 × 日级NAV (TP4/SL2, K=2) ===")
    gres = []
    navs = {}
    for lab, f in gates:
        tr = trades_gap if f is None else [t for t in trades_gap if f(t[3])]
        if len(tr) < 10:
            print(f"  {lab:<18} 交易不足10笔, 跳过")
            continue
        ann, dd, fills, nav = portfolio(tr)
        rets = np.array([t[2] for t in tr])
        wr = (rets > 0).mean() * 100
        avg = rets.mean() * 100
        gres.append({"gate": lab, "trades": len(tr), "fills": fills, "wr": wr,
                     "avg": avg, "ann": ann * 100, "dd": dd * 100,
                     "ratio": ann / abs(dd) if dd != 0 else np.nan})
        navs[lab] = nav
        print(f"  {lab:<18} 交易{len(tr):<4} 成交{fills:<4} 胜率{wr:4.1f}% "
              f"均笔{avg:+5.2f}% 年化{ann*100:+7.1f}% 回撤{dd*100:6.1f}%", flush=True)
    gres_df = pd.DataFrame(gres).sort_values("ratio", ascending=False,
                                             na_position="last")
    gres_df.to_csv(os.path.join(OUT_DIR, "a_gate_grid.csv"), index=False,
                   encoding="utf-8-sig")
    print("\n年化+回撤评分排名 (评分=年化/|回撤|):")
    for _, r in gres_df.iterrows():
        print(f"  {r.gate:<18} 年化{r.ann:+6.1f}% 回撤{r.dd:5.1f}% 评分{r.ratio:.2f}")

    # 基线 vs 最优门槛 逐年对比
    best = gres_df.iloc[0].gate
    ydf = []
    for lab in ["全部(基线)", best]:
        nav = navs[lab]
        y = pd.DataFrame({"date": dates[start_i:], "nav": nav})
        y["year"] = pd.to_datetime(y.date).dt.year
        yy = y.groupby("year").nav.last()
        yret = (yy.pct_change().dropna() * 100).round(1)
        ydf.append(pd.Series(yret, name=lab))
    yc = pd.concat(ydf, axis=1)
    yc.to_csv(os.path.join(OUT_DIR, "a_gate_yearly.csv"), encoding="utf-8-sig")
    print("\n逐年收益 (%):")
    print(yc.to_string())
    print(f"\n总用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
