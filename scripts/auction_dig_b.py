"""一进二 v3 四因子权重独立复现 + 四因子打分策略回测 (选题 B)

目标 (issue #65-B): 在 agent 实现里独立复现 9 万样本的 v3 权重
(连板/量比/封板强度/竞价gap 四因子), 并以赚钱为目的给出可执行回测。

口径与基线一致 (docs/handover-research-ashare.md 2.2 / 6.3 / 6.4 / 6.5):
- 日线: D:\\tsp-data\\kline_daily_enriched (2021-01~2026-07), chg = close.pct_change(fill_method=None)
- 涨停阈值: 代码 300/688/8/4 开头 19.8%, 其余 9.8%; 晋级 promote = 次日涨幅 >= 阈值-0.1
- 连板 streak = 连续涨停天数; 量比 volr = 量/5日均量(含当日); 封板强度 pos = (close-low)/(high-low)
- 竞价 gap_today = 涨停日开盘/前收-1 (基线 8.2万 表口径, 涨停日自身高开)
- 入场 gap_next = 次日开盘/涨停日收盘-1 (T+1 09:25 竞价≈开盘, 买入时可知)
- 四因子评分: 连板 2板+1 / 3板++2; 量比<1.5 +1 / 1.5-3 -1; pos>0.9 +1 / <0.7 -2; 竞价gap 3-6% +1
  (gap 因子两种口径都测: 基线口径 gap_today 与入场口径 gap_next)

策略执行 (日线口径落实 v3 执行规则, 硬约束全开):
- T 收盘涨停事件评分>=S → T+1 开盘买入(可买区 gap_next<=cap) → T+1 买入当日禁卖(T+1 合规)
- T+2 起逐日: 当日涨幅>=晋级阈值 → 涨停骑乘; 未封板 → 当日收盘卖出(炸板/未晋级必走)
- 最长持有 6 个交易日, 第 6 日收盘强平
- 资金口径: 日级NAV + 槽位K + 现金约束 + 逐日按收盘重估 + 同批先到先得(评分高者优先)
- 宇宙过滤: universe_filter.json ok=4951 + 价格>=2(raw_close) + 停牌跳过; 无未来函数
"""
import glob, json, os, sys, time
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DATA_DIR = r"D:\tsp-data\kline_daily_enriched"
OUT_DIR = r"output\auction_dig"
UNIVERSE = r"C:\Users\j6752\.dsh\superagent-tools\universe_filter.json"
D0, D1 = "2021-01-01", "2026-07-13"   # 与基线同数据窗
GAP0 = pd.Timestamp("2021-06-01")     # 竞价gap表与 8.2 万样本同窗
MAXHOLD = 6                            # 入场日起最长持有交易日数(入场=T+1, 首个可卖日=T+2)
SCORES = [None, 1, 2, 3, 4]            # None = 无评分门槛
CAPS = [0.03, 0.06, 0.095]              # 可买区 入场gap 上限(0.095=允许近一字高开)
GMINS = [-0.15, -0.03, 0.01, 0.03, 0.06]  # 入场gap 下限(深低开/平开/高开1%/3%/6%)
KS = [2, 3, 5]                         # 槽位数

t0 = time.time()


def load_pivots():
    cache_path = os.path.join(OUT_DIR, "pivots_cache.pkl")
    if os.path.exists(cache_path):
        print("读取 pivots 缓存:", cache_path, flush=True)
        c = pd.read_pickle(cache_path)
        return c["close"], c["open"], c["high"], c["low"], c["vol"], c["raw_close"]
    os.makedirs(OUT_DIR, exist_ok=True)
    frames = []
    for p in sorted(glob.glob(DATA_DIR + r"\date=*")):
        d = p.split("date=")[1]
        if d < D0 or d > D1:
            continue
        f = glob.glob(p + r"\*.parquet")
        if f:
            frames.append(pq.read_table(
                f[0], columns=["symbol", "date", "open", "high", "low",
                               "close", "volume", "raw_close"]).to_pandas())
    raw = pd.concat(frames, ignore_index=True)
    print(f"原始行数 {len(raw)}, 加载用时 {time.time()-t0:.0f}s", flush=True)
    piv = {}
    for col, agg in [("close", "last"), ("raw_close", "last"), ("open", "first"),
                     ("high", "max"), ("low", "min"), ("volume", "sum")]:
        piv[col] = raw.pivot_table(index="date", columns="symbol",
                                   values=col, aggfunc=agg)
        piv[col].index = pd.to_datetime(piv[col].index)
    pd.to_pickle({"close": piv["close"], "open": piv["open"], "high": piv["high"],
                  "low": piv["low"], "vol": piv["volume"],
                  "raw_close": piv["raw_close"]}, cache_path)
    return piv["close"], piv["open"], piv["high"], piv["low"], piv["volume"], piv["raw_close"]


def th_of(code):
    """分板阈值: 300/688/8/4 开头 20cm(19.8%), 其余 10cm(9.8%) —— 与基线一致"""
    return 19.8 if code[:3].startswith(("300", "688", "8", "4")) else 9.8


def main():
    close, openp, high, low, vol, rclose = load_pivots()
    dates = list(close.index)
    n_days = len(dates)
    codes_plain = [str(c).split(".")[0] for c in close.columns]
    th = np.array([th_of(c) for c in codes_plain]) / 100.0
    pth = (np.array([th_of(c) for c in codes_plain]) - 0.1) / 100.0

    C_close = close.to_numpy(float)
    C_open = openp.to_numpy(float)
    C_high = high.to_numpy(float)
    C_low = low.to_numpy(float)
    C_vol = vol.to_numpy(float)
    C_raw = rclose.to_numpy(float)
    chg = close.pct_change(fill_method=None)
    C_chg = chg.to_numpy(float)

    is_lu = C_chg >= th[None, :]
    promote = np.roll(C_chg, -1, axis=0) >= pth[None, :]
    promote[-1] = False

    S_streak = np.zeros_like(is_lu, dtype=np.int32)
    cnt = np.zeros(is_lu.shape[1], dtype=np.int32)
    for i in range(n_days):
        cnt = np.where(is_lu[i], cnt + 1, 0)
        S_streak[i] = cnt

    C_volr = C_vol / vol.rolling(5).mean().to_numpy(float)   # 量比(含当日)
    hl = C_high - C_low
    C_pos = (C_close - C_low) / np.where(hl == 0, np.nan, hl)  # 封板强度(收盘位置)
    C_gap = C_open / np.roll(C_close, 1, axis=0) - 1
    C_gap[0] = np.nan

    # ===== 全历史涨停事件 (2021-01~2026-07) =====
    rows = []
    for i in range(n_days - 1):
        js = np.nonzero(is_lu[i])[0]
        if len(js) == 0:
            continue
        for j in js:
            rows.append((codes_plain[j], dates[i], S_streak[i, j], C_volr[i, j],
                         C_pos[i, j], C_gap[i, j], C_gap[i + 1, j], promote[i, j]))
    ev = pd.DataFrame(rows, columns=["code", "date", "streak", "volr", "pos",
                                     "gap_today", "gap_next", "promote"])
    print(f"全历史涨停事件: {len(ev)} 只, 晋级基线 {ev.promote.mean()*100:.1f}% "
          f"(基线声称 90111 / 22.0%), 用时 {time.time()-t0:.0f}s\n", flush=True)

    claims = []

    def seg(df, mask, label, claim=None):
        sub = df[mask]
        n = len(sub)
        r = sub.promote.mean() * 100 if n else np.nan
        claims.append({"table": tb, "label": label, "n": n, "promote": r,
                       "claim": claim})
        print(f"  {label:<18} n={n:<6} 晋级率 {r:5.1f}%"
              + (f"  声称 {claim:.1f}%" if claim is not None else ""))

    print("=== 复现表1: 连板高度 (声称 17.3/32.0/49.4) ===")
    tb = "连板"
    seg(ev, ev.streak == 1, "首板", 17.3)
    seg(ev, ev.streak == 2, "2连板", 32.0)
    seg(ev, ev.streak >= 3, "3连板+", 49.4)

    print("=== 复现表2: 量比 (声称 <1.5 24.6 / 1.5-3 18.4) ===")
    tb = "量比"
    seg(ev, ev.volr < 1.5, "量比<1.5", 24.6)
    seg(ev, (ev.volr >= 1.5) & (ev.volr < 3), "1.5-3", 18.4)
    seg(ev, (ev.volr >= 3) & (ev.volr < 6), "3-6", None)
    seg(ev, ev.volr >= 6, ">=6", None)

    print("=== 复现表3: 封板强度 (声称 顶封19.5 / 弱封11.2) ===")
    tb = "封板强度"
    seg(ev, ev.pos > 0.9, "收盘在顶(>0.9)", 19.5)
    seg(ev, (ev.pos >= 0.7) & (ev.pos <= 0.9), "0.7-0.9", None)
    seg(ev, ev.pos < 0.7, "<0.7弱封", 11.2)

    # ===== 复现表4: 涨停日自身竞价gap (基线 8.2万 口径, 声称 平开15.5/1-3%16.1/3-6%23.5/一字40.6) =====
    gmask = ev.gap_today.notna() & (ev.gap_today > -0.15) & (ev.gap_today < 0.15) \
        & (ev.date > GAP0)
    gv = ev[gmask]
    print(f"\n=== 复现表4: 涨停日自身竞价gap分档 (gap有效 {len(gv)}, 基线口径) ===")
    tb = "竞价gap(涨停日)"
    for lo, hi, lab, claim in [(-0.15, -0.03, "低开<-3%", None),
                               (-0.03, -0.01, "低开-3~-1%", None),
                               (-0.01, 0.01, "平开±1%", 15.5),
                               (0.01, 0.03, "高开1-3%", 16.1),
                               (0.03, 0.06, "高开3-6%", 23.5),
                               (0.06, 0.15, "高开>6%(一字区)", 40.6)]:
        seg(gv, (gv.gap_today >= lo) & (gv.gap_today < hi), lab, claim)

    # ===== 补充表5: 入场日竞价gap (T+1 开盘/涨停日收盘-1, 实际买入可观察口径) =====
    nmask = ev.gap_next.notna() & (ev.gap_next > -0.15) & (ev.gap_next < 0.15) \
        & (ev.date > GAP0)
    nv = ev[nmask]
    print(f"\n=== 补充表5: 入场日竞价gap分档 (T+1开盘买入口径, n={len(nv)}) ===")
    tb = "竞价gap(入场日)"
    nrows = []
    for lo, hi, lab in [(-0.15, -0.03, "低开<-3%"), (-0.03, -0.01, "低开-3~-1%"),
                        (-0.01, 0.01, "平开±1%"), (0.01, 0.03, "高开1-3%"),
                        (0.03, 0.06, "高开3-6%"), (0.06, 0.15, "高开>6%(一字区)")]:
        sub = nv[(nv.gap_next >= lo) & (nv.gap_next < hi)]
        if len(sub) < 30:
            continue
        nrows.append({"label": lab, "n": len(sub),
                      "promote": sub.promote.mean() * 100})
        print(f"  {lab:<14} n={len(sub):<6} 晋级率 {sub.promote.mean()*100:5.1f}%")
    pd.DataFrame(nrows).to_csv(os.path.join(OUT_DIR, "b_gap_next_bins.csv"),
                               index=False, encoding="utf-8-sig")

    # ===== 四因子评分 × 晋级率 (gap 因子按基线口径 gap_today) =====
    def score4(st, vr, p, g):
        s = 0
        if st >= 3:
            s += 2
        elif st == 2:
            s += 1
        if not np.isnan(vr):
            if vr < 1.5:
                s += 1
            elif vr < 3:
                s -= 1
        if not np.isnan(p):
            if p > 0.9:
                s += 1
            elif p < 0.7:
                s -= 2
        if not np.isnan(g) and 0.03 <= g < 0.06:
            s += 1
        return s

    gv = gv.assign(score=[score4(a, b, c, d) for a, b, c, d in
                          zip(gv.streak, gv.volr, gv.pos, gv.gap_today)])
    print("\n=== 四因子评分梯度 × 晋级率 (gap_today 口径, gap有效子集) ===")
    srows = []
    for s in sorted(gv.score.unique()):
        sub = gv[gv.score == s]
        srows.append({"score": s, "n": len(sub), "promote": sub.promote.mean() * 100})
        print(f"  评分{s:+d}: n={len(sub):<6} 晋级率 {sub.promote.mean()*100:5.1f}%")
    pd.DataFrame(srows).to_csv(os.path.join(OUT_DIR, "b_score_rates.csv"), index=False)
    pd.DataFrame(claims).to_csv(os.path.join(OUT_DIR, "b_repro_tables.csv"),
                                index=False, encoding="utf-8-sig")

    # ===== 策略回测: 四因子评分 → T+1开盘买 → T+2起涨停骑乘/收盘卖 =====
    uf = json.load(open(UNIVERSE, encoding="utf-8"))
    okset = {r["code"] for r in uf["ok"]}
    print(f"\n宇宙过滤 ok={len(okset)} 只", flush=True)

    sims = []   # [s_today, s_next, gap_next, entry_i, code, j, entry, res, promote]
    for i in range(n_days - 1):
        js = np.nonzero(is_lu[i])[0]
        if len(js) == 0:
            continue
        for j in js:
            g = C_gap[i + 1, j]
            if np.isnan(g) or g <= -0.15 or g >= 0.15:
                continue
            entry = C_open[i + 1, j]
            if np.isnan(entry) or entry <= 0:
                continue
            if np.isnan(C_vol[i + 1, j]) or not (C_vol[i + 1, j] > 0):
                continue
            code = codes_plain[j]
            if code not in okset:
                continue
            rp = C_raw[i, j]
            if np.isnan(rp) or rp < 2:
                continue
            sims.append([score4(S_streak[i, j], C_volr[i, j], C_pos[i, j],
                                C_gap[i, j]),
                         score4(S_streak[i, j], C_volr[i, j], C_pos[i, j], g),
                         g, i + 1, code, j, entry, None, bool(promote[i, j])])
    print(f"可回测信号(宇宙过滤后): {len(sims)} 笔", flush=True)

    def simulate(sg):
        """T+2 起: 涨停骑乘(涨幅>=晋级阈值), 未封板当日收盘卖; 最长 MAXHOLD 日强平"""
        ei, j, entry = sg[3], sg[5], sg[6]
        exit_d = None
        exit_p = None
        for k in range(2, MAXHOLD + 1):
            d = ei + k
            if d >= n_days:
                break
            c = C_close[d, j]
            if np.isnan(c):
                continue
            chgd = C_chg[d, j]
            if not np.isnan(chgd) and chgd >= pth[j]:
                exit_d, exit_p = d, c
                continue
            exit_d, exit_p = d, c
            break
        if exit_d is None:
            return None
        return (exit_d, exit_p / entry - 1)

    for sg in sims:
        sg[7] = simulate(sg)

    # 晋级 vs 未晋级 的实盘收益拆解 (晋级率高 ≠ 赚钱)
    ok_all = [s for s in sims if s[7] is not None]
    pr = np.array([s[7][1] for s in ok_all if s[8]])
    npr = np.array([s[7][1] for s in ok_all if not s[8]])
    print(f"\n=== 交易收益拆解 (全部可模拟信号, T+1开盘买/T+2起收盘卖) ===")
    print(f"晋级组(T+1封板): n={len(pr):<6} 均笔 {pr.mean()*100:+5.2f}% "
          f"胜率 {(pr > 0).mean()*100:4.1f}%")
    print(f"未晋级组:       n={len(npr):<6} 均笔 {npr.mean()*100:+5.2f}% "
          f"胜率 {(npr > 0).mean()*100:4.1f}%")

    # 入场gap 分档 × 交易收益 (哪一档赚钱)
    print("\n=== 入场gap分档 × 交易收益 (全部可模拟信号) ===")
    grows = []
    for lo, hi, lab in [(-0.15, -0.03, "低开<-3%"), (-0.03, -0.01, "低开-3~-1%"),
                        (-0.01, 0.01, "平开±1%"), (0.01, 0.03, "高开1-3%"),
                        (0.03, 0.06, "高开3-6%"), (0.06, 0.15, "高开>6%(一字区)")]:
        sub = [s for s in ok_all if lo <= s[2] < hi]
        if len(sub) < 30:
            continue
        r = np.array([s[7][1] for s in sub])
        prm = np.array([s[8] for s in sub]).mean() * 100
        grows.append({"label": lab, "n": len(sub), "promote": prm,
                      "wr": (r > 0).mean() * 100, "avg": r.mean() * 100})
        print(f"  {lab:<14} n={len(sub):<6} 晋级率 {prm:5.1f}% "
              f"交易胜率 {(r > 0).mean()*100:4.1f}% 均笔 {r.mean()*100:+5.2f}%")
    pd.DataFrame(grows).to_csv(os.path.join(OUT_DIR, "b_gap_trade_pnl.csv"),
                               index=False, encoding="utf-8-sig")

    def portfolio(trades, K, start_i):
        """日级NAV: 槽位K+现金约束, 逐日按收盘重估, 同批先到先得(评分高者优先)
        trade = [score, gap_next, entry_i, code, j, entry, (exit_d, ret)]"""
        cash = 1.0
        pos = {}       # tid -> [j, entry, exit_d, ret, last_close]
        nav = []
        fills = 0
        tq = sorted(trades, key=lambda t: (t[2], -t[0], t[3]))
        nxt = 0
        for i in range(start_i, n_days):
            for tid in list(pos.keys()):
                p = pos[tid]
                if i >= p[2]:
                    cash += (1.0 / K) * (1 + p[3])
                    fills += 1
                    del pos[tid]
            while nxt < len(tq) and tq[nxt][2] <= i:
                t = tq[nxt]
                nxt += 1
                if t[2] == i and len(pos) < K and cash >= 1.0 / K:
                    cash -= 1.0 / K
                    pos[id(t)] = [t[4], t[5], t[6][0], t[6][1], t[5]]
            value = 0.0
            for p in pos.values():
                c = C_close[i, p[0]]
                if not np.isnan(c):
                    p[4] = c
                value += (1.0 / K) * (p[4] / p[1])
            nav.append(cash + value)
        nav = np.array(nav)
        dd = (nav / np.maximum.accumulate(nav) - 1).min()
        years = (dates[-1] - dates[start_i]).days / 365.25
        ann = nav[-1] ** (1 / years) - 1
        rets = np.array([t[6][1] for t in tq])
        wr = (rets > 0).mean() * 100 if len(rets) else np.nan
        avg = rets.mean() * 100 if len(rets) else np.nan
        return ann, dd, fills, wr, avg, nav

    start_i = min(s[3] for s in sims)
    grid = []
    best_cfg = None
    for gsrc in ("today", "next"):
        for S in SCORES:
            for cap in CAPS:
                for gmin in GMINS:
                    for K in KS:
                        trades = [[(s[0] if gsrc == "today" else s[1]), s[2],
                                   s[3], s[4], s[5], s[6], s[7]]
                                  for s in sims if s[7] is not None
                                  and (S is None or
                                       (s[0] if gsrc == "today" else s[1]) >= S)
                                  and gmin < s[2] <= cap]
                        if len(trades) < 20:
                            continue
                        ann, dd, fills, wr, avg, nav = portfolio(trades, K, start_i)
                        rec = dict(gsrc=gsrc, score_min=("-" if S is None else S),
                                   cap=cap, gmin=gmin, K=K, trades=len(trades),
                                   fills=fills, wr=wr, avg=avg, ann=ann * 100,
                                   dd=dd * 100,
                                   ratio=ann / abs(dd) if dd != 0 else np.nan)
                        grid.append(rec)
                        print(f"gap因子={gsrc} S>={'-' if S is None else S} "
                              f"入场gap∈({gmin},{cap}] K={K}: 信号{len(trades):4d} "
                              f"成交{fills:3d} 胜率{wr:4.1f}% 均笔{avg:+5.2f}% "
                              f"年化{ann*100:+7.1f}% 回撤{dd*100:6.1f}%", flush=True)
                        if best_cfg is None or ann / abs(dd) > best_cfg[0]:
                            best_cfg = (ann / abs(dd), rec, nav, trades)
    gdf = pd.DataFrame(grid).sort_values("ratio", ascending=False,
                                         na_position="last")
    gdf.to_csv(os.path.join(OUT_DIR, "b_backtest_grid.csv"), index=False,
               encoding="utf-8-sig")
    print("\n=== 回测网格排名 (评分=年化/|回撤|, 前10) ===")
    for _, r in gdf.head(10).iterrows():
        print(f"  gap因子={r.gsrc} S>={r.score_min} 入场gap∈({r.gmin},{r.cap}] "
              f"K={int(r.K)}: 年化{r.ann:+6.1f}% 回撤{r.dd:5.1f}% 成交{int(r.fills)} "
              f"胜率{r.wr:.1f}% 评分{r.ratio:.2f}")

    # 最优配置净值 + 逐年
    _, best, nav, _ = best_cfg
    ydf = pd.DataFrame({"date": dates[start_i:], "nav": nav})
    ydf.to_csv(os.path.join(OUT_DIR, "b_best_equity.csv"), index=False)
    ydf["year"] = pd.to_datetime(ydf.date).dt.year
    yearly = ydf.groupby("year").nav.last()
    yret = yearly.pct_change().dropna() * 100
    print(f"\n最优配置 (gap因子={best['gsrc']}, S>={best['score_min']}, "
          f"入场gap∈({best['gmin']},{best['cap']}], K={int(best['K'])}) 逐年:")
    for y, r in yret.items():
        print(f"  {y}: {r:+6.1f}%")

    # 全信号基线配置 (S无门槛, 入场gap<=6%, K=2) 净值+逐年
    trades_all = [[s[0], s[2], s[3], s[4], s[5], s[6], s[7]]
                  for s in sims if s[7] is not None and s[2] <= 0.06]
    _, _, _, _, _, nav_all = portfolio(trades_all, 2, start_i)
    pd.DataFrame({"date": dates[start_i:], "nav": nav_all}).to_csv(
        os.path.join(OUT_DIR, "b_all_equity.csv"), index=False)
    ya = pd.DataFrame({"date": dates[start_i:], "nav": nav_all})
    ya["year"] = pd.to_datetime(ya.date).dt.year
    ya_ret = (ya.groupby("year").nav.last().pct_change().dropna() * 100).round(1)
    print(f"\n全信号基线配置 (S无门槛, 入场gap<=6%, K=2) 逐年: {ya_ret.to_dict()}")
    print(f"总用时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
