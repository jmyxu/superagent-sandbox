"""低波腿增强研究（GitHub 工单 #64：任选 A/B/C，赚钱优先）。

基线（工单口径）：低波腿 = 每 20 交易日轮换，选 20 日收益波动率最低 Top5
（20 日日均成交额 > 2000 万），次日开盘买入（T+1），持有 30 日后收盘卖出，
单笔往返费率 0.05%，K=5 槽位等权。基线指标：单腿年化 +38.7% / 胜率 57.5% /
226 笔（2026-11 复权因子旧版本数据，见 docs/lowvol-leg-enhance.md 第 2 节）。

本脚本在现行数据（2026-11-30 TSP 复权因子更新后）上复现基线并研究三个方向：
  A. 低波+高股息：Top5 内按问财历史股息率（报告期口径）加权；
  B. 低波+动量过滤：候选池剔除负动量股（20 日累计收益 ≤ 0 剔除）；
  C. 低波持有期再校准：持有 20/25/30/35/40/50/60 日。

硬约束：T+1（次日开盘成交）/ 宇宙过滤（ST/退市/低价/停牌）/ 无未来函数 /
日级 NAV + K=5 槽位 + 现金（严格模拟，入场日槽位或现金不足则跳过）。

数据：D:\\tsp-data\\kline_daily_enriched\\date=YYYY-MM-DD\\part.parquet
（qfq 日线，2021-01-01 ~ 2026-07-13；2026-07-14 起为采集缺口，见 screener.py
第 7 条数据坑）。

用法：
    python scripts/lowvol_leg_enhance.py selftest    # 无未来函数 + T+1 自检
    python scripts/lowvol_leg_enhance.py grid        # A/B/C 全网格 → output/lowvol_leg_enhance/grid_results.csv
    python scripts/lowvol_leg_enhance.py pull-div    # 拉取问财历史股息率（A 用，慢速限流）
    python scripts/lowvol_leg_enhance.py divweight   # A：股息率加权对比（依赖 pull-div 结果）
    python scripts/lowvol_leg_enhance.py winner      # 最优参数（B）详细输出 + 图
"""
import glob, json, os, sys, time, urllib.parse, urllib.request
import numpy as np
import pandas as pd

DATA = r"D:\tsp-data\kline_daily_enriched"
UNIVERSE_FILTER = r"C:\Users\j6752\.dsh\superagent-tools\universe_filter.json"
OUT = "output/lowvol_leg_enhance"
START = pd.Timestamp("2022-08-01")
DATA_START, DATA_END = "2021-01-01", "2026-07-13"   # 数据窗口（含 07-13）
COMMISSION = 0.0005  # 往返费率，与基线脚本同口径
AMT_FLOOR = 2e7      # 20 日均额 > 2000 万
TOP_N, K, REBAL = 5, 5, 20
WENCAL_URL = "http://100.117.244.127:3025/wc?q={q}"


def load_pivots():
    parts = sorted(glob.glob(os.path.join(DATA, "date=*")))
    frames = []
    for p in parts:
        d = os.path.basename(p).split("date=")[1]
        if d < DATA_START or d > DATA_END:
            continue
        fs = glob.glob(os.path.join(p, "*.parquet"))
        if fs:
            frames.append(pd.read_parquet(fs[0],
                columns=["symbol", "date", "open", "high", "low", "close", "volume", "amount"]))
    if not frames:
        raise SystemExit(f"未找到数据: {DATA}")
    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    return {k: raw.pivot_table(index="date", columns="symbol", values=k)
            for k in ["close", "open", "high", "low", "volume", "amount"]}


def load_universe():
    """宇宙过滤：排除 ST/退市/低价<2 元/停牌（静态快照，见交接文档）。"""
    if not os.path.exists(UNIVERSE_FILTER):
        print(f"[warn] 宇宙过滤器缺失 {UNIVERSE_FILTER}，回退为不过滤", flush=True)
        return set()
    u = json.load(open(UNIVERSE_FILTER, encoding="utf-8"))
    return {b["code"] for b in u.get("bad", [])}


def prepare(use_filter=True):
    pv = load_pivots()
    close, openp, high, low, vol, amt = (pv[k] for k in ["close", "open", "high", "low", "volume", "amount"])
    for df in (close, openp, high, low, vol, amt):
        df.index = pd.to_datetime(df.index)
    chg = close.ffill().pct_change(fill_method=None)  # 停牌期记 0 收益（基线同口径）
    dates = list(close.index)
    start_i = next(i for i, d in enumerate(dates) if d >= START)
    years = (dates[-1] - START).days / 365.25
    bad = load_universe() if use_filter else set()
    bad_syms = {s for code in bad for s in close.columns if s.startswith(code)}
    return close, openp, high, low, vol, amt, chg, dates, start_i, years, bad_syms


def gen_trades(close, openp, high, low, vol, amt, chg, dates, start_i, bad_syms,
               vol_win=20, hold=30, top_n=5, amt_floor=AMT_FLOOR, cadence="step",
               mom_kind=None, mom_win=20, mom_thresh=0.0, use_filter=True,
               start=None, end=None):
    """逐笔交易：t 日收盘选股 → t+1 开盘买入 → t+hold 收盘卖出（无未来函数）。"""
    tr = []
    lo = start_i if start is None else next(i for i, d in enumerate(dates) if d >= start)
    hi = len(dates) - 1 if end is None else next(i for i, d in enumerate(dates) if d >= end)
    for i in range(lo, hi):
        if i + 1 >= len(dates):
            continue
        if cadence == "step":
            if (i - start_i) % REBAL != 0:
                continue
        else:  # month_end: 当月最后一个交易日
            if dates[i + 1].month == dates[i].month:
                continue
        stdv = chg.iloc[max(0, i - vol_win + 1):i + 1].std()
        amt_ok = amt.iloc[max(0, i - 19):i + 1].mean() > amt_floor
        pool = stdv[amt_ok].dropna()
        if use_filter:
            pool = pool[~pool.index.isin(bad_syms)]
        n_dropped = 0
        if mom_kind is not None:
            if mom_kind == "cum":
                mom = close.iloc[i] / close.iloc[max(0, i - mom_win)] - 1
            else:  # mean
                mom = chg.iloc[max(0, i - mom_win + 1):i + 1].mean()
            mom = mom.reindex(pool.index)
            n_dropped = int((mom <= mom_thresh).sum())
            pool = pool[mom > mom_thresh]
        pool = pool.nsmallest(top_n)
        d1 = dates[i + 1]
        for code in pool.index:
            entry = openp.loc[d1, code]
            if pd.isna(entry) or entry <= 0:
                continue
            j = min(i + hold, len(dates) - 1)
            exit_px = close.iloc[j][code]
            if pd.isna(exit_px):
                continue
            tr.append({"rebal_i": i, "rebal_date": str(dates[i].date()), "entry_i": i + 1,
                       "entry_date": str(d1.date()), "exit_i": j, "exit_date": str(dates[j].date()),
                       "code": code, "ret": exit_px / entry - 1 - COMMISSION,
                       "mom_dropped": n_dropped, "hold": hold})
    return tr


def product_stats(tr, top_n=5):
    arr = np.array([t["ret"] for t in tr])
    nav = np.prod(1 + arr / top_n)
    cum = np.cumprod(1 + arr / top_n)
    dd = (cum / np.maximum.accumulate(cum) - 1).min()
    return dict(n=len(arr), win=(arr > 0).mean() * 100, ann=(nav ** (1 / YEARS) - 1) * 100,
                dd=dd * 100, mean=arr.mean() * 100, med=np.median(arr) * 100, nav=nav)


def strict_sim(tr, dates, close, openp, start_i, years, K=5):
    """严格资金约束：日级 NAV（收盘市值）+ K 槽位 + 现金；入场日无槽/无现金则跳过。"""
    tq = sorted(tr, key=lambda t: t["entry_i"])
    cash, pos, fills, skipped, qi = 1.0, {}, 0, 0, 0
    navs = []
    for i in range(start_i, len(dates)):
        d = dates[i]
        while qi < len(tq) and tq[qi]["entry_i"] <= i:
            t = tq[qi]; qi += 1
            if t["entry_i"] == i and len(pos) < K and cash >= 1.0 / K - 1e-12:
                entry = openp.loc[d, t["code"]]
                if pd.isna(entry) or entry <= 0:
                    skipped += 1
                    continue
                cash -= 1.0 / K
                pos[id(t)] = (t["exit_i"], 1.0 / K, t["code"], entry)
            else:
                skipped += 1
        for tid in list(pos.keys()):
            ex_i, alloc, code, entry = pos[tid]
            if ex_i <= i:
                px = close.iloc[i][code]
                if pd.isna(px):
                    px = entry
                cash += alloc * px / entry
                fills += 1
                del pos[tid]
        mv = 0.0
        for _, alloc, code, entry in pos.values():
            px = close.iloc[i][code]
            mv += alloc * (px / entry) if (not pd.isna(px) and entry > 0) else alloc
        navs.append(cash + mv)
    navs = np.array(navs)
    yr = {}
    for y in range(START.year, dates[-1].year + 1):
        idx = [j for j, i in enumerate(range(start_i, len(dates))) if dates[i].year == y]
        if idx and idx[-1] < len(navs):
            yr[y] = (navs[idx[-1]] / navs[idx[0]] - 1) * 100
    return dict(fills=fills, skipped=skipped, ann=(navs[-1] ** (1 / years) - 1) * 100,
                dd=(pd.Series(navs) / pd.Series(navs).cummax() - 1).min() * 100,
                final=navs[-1], yearly=yr, nav=navs)


def selftest():
    """无未来函数自检（合成小面板）：(1) T+1 次日开盘成交、出场晚于入场；
    (2) 只改动最后一日收盘价，不改变此前任何轮换日的选股结果。"""
    rng = np.random.default_rng(7)
    syms = [f"{i:06d}.SH" for i in range(10)]
    dates = pd.bdate_range("2022-01-03", periods=200)
    close = pd.DataFrame(rng.lognormal(0.0005, 0.02, (200, 10)).cumprod(axis=0) * 10,
                         index=dates, columns=syms)
    openp = close * rng.uniform(0.99, 1.01, (200, 10))
    amt = pd.DataFrame(rng.uniform(5e7, 1e9, (200, 10)), index=dates, columns=syms)
    vol = pd.DataFrame(rng.uniform(1e6, 1e7, (200, 10)), index=dates, columns=syms)
    chg = close.ffill().pct_change(fill_method=None)
    global YEARS
    YEARS = (dates[-1] - dates[0]).days / 365.25
    start_i = next(i for i, d in enumerate(dates) if d >= START)
    args = (close, openp, None, None, vol, amt, chg, dates, start_i, set())

    def picks_at(close_v):
        tr = gen_trades(close_v, openp, None, None, vol, amt, chg, dates, start_i, set())
        return {(t["rebal_i"], t["code"]) for t in tr}

    base = picks_at(close)
    close2 = close.copy()
    close2.iloc[-1] *= 1.5
    pert = picks_at(close2)
    assert base == pert, "最后一日价格变化改写了历史选股 → 存在未来函数！"
    for t in gen_trades(close, openp, None, None, vol, amt, chg, dates, start_i, set()):
        assert t["entry_i"] == t["rebal_i"] + 1 and t["exit_i"] > t["entry_i"], "T+1 违反"
    print("selftest 通过: 无未来函数 + T+1 成立", flush=True)


def grid():
    os.makedirs(OUT, exist_ok=True)
    close, openp, high, low, vol, amt, chg, dates, start_i, years, bad_syms = prepare()
    global YEARS
    YEARS = years
    rows = []

    def cell(name, **kw):
        tr = gen_trades(close, openp, high, low, vol, amt, chg, dates, start_i, bad_syms, **kw)
        s = product_stats(tr)
        rows.append(dict(name=name, **s, **{f"p_{k}": v for k, v in kw.items()}))
        print(f"{name:<32} n={s['n']:4d} 胜率={s['win']:5.1f}% 年化={s['ann']:+6.1f}% "
              f"回撤={s['dd']:6.1f}% 均笔={s['mean']:+5.2f}% 中位={s['med']:+5.2f}%", flush=True)

    print("== 基线复现（无宇宙过滤 = 工单 #64 口径）==", flush=True)
    cell("基线 hold30 [未过滤]", vol_win=20, hold=30, use_filter=False)
    cell("基线 hold20 [未过滤]", vol_win=20, hold=20, use_filter=False)
    print("== 基线（宇宙过滤 ON，硬约束口径）==", flush=True)
    cell("基线 hold30 [过滤]", vol_win=20, hold=30)
    print("== C: 持有期再校准 ==", flush=True)
    for hd in [20, 25, 30, 35, 40, 50, 60]:
        cell(f"C hold{hd}", vol_win=20, hold=hd)
    print("== C: 波动窗口 ==", flush=True)
    for vw in [10, 30, 60]:
        cell(f"C {vw}vol/hold30", vol_win=vw, hold=30)
        cell(f"C {vw}vol/hold20", vol_win=vw, hold=20)
    print("== B: 动量过滤（hold30 基准）==", flush=True)
    for mw in [15, 20, 30, 60, 120]:
        cell(f"B mom{mw}cum>0", vol_win=20, hold=30, mom_kind="cum", mom_win=mw, mom_thresh=0.0)
    print("== B: 阈值与持有期 ==", flush=True)
    for mt in [0.0, 0.02, -0.05]:
        cell(f"B mom20cum>{mt:+}", vol_win=20, hold=30, mom_kind="cum", mom_win=20, mom_thresh=mt)
    for hd in [25, 32, 35]:
        cell(f"B mom20cum>0/hold{hd}", vol_win=20, hold=hd, mom_kind="cum", mom_win=20, mom_thresh=0.0)
    print("== 月末轮换交叉验证 ==", flush=True)
    cell("月末 hold30", vol_win=20, hold=30, cadence="month_end")
    cell("月末 B mom20cum>0/hold30", vol_win=20, hold=30, cadence="month_end",
         mom_kind="cum", mom_win=20, mom_thresh=0.0)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "grid_results.csv"), index=False)
    print(f"→ {os.path.join(OUT, 'grid_results.csv')}", flush=True)


def pull_div():
    """拉取问财历史股息率（报告期口径，点位时间=查询日）：48 个轮换日 × 1 查询，限流慢速。"""
    os.makedirs(OUT, exist_ok=True)
    close, openp, high, low, vol, amt, chg, dates, start_i, years, bad_syms = prepare(use_filter=False)
    sel_dates = [dates[i] for i in range(start_i, len(dates) - 1) if (i - start_i) % REBAL == 0]
    rows = []

    def wc(q, retries=4):
        url = WENCAL_URL.format(q=urllib.parse.quote(q))
        for a in range(retries):
            try:
                r = urllib.request.urlopen(url, timeout=90)
                d = json.loads(r.read().decode("utf-8"))
                if d.get("data") is not None:
                    return d["data"]
                time.sleep(6)
            except Exception as e:
                print(f"  retry {a}: {e}", flush=True)
                time.sleep(6)
        return None

    for idx, d in enumerate(sel_dates):
        data = wc(f"{d.year}年{d.month}月{d.day}日股息率大于0")
        if data is None:
            print(f"FAIL {d.date()}", flush=True)
            continue
        for row in data:
            code = row.get("股票代码")
            if not code:
                continue
            for k, v in row.items():
                if "股息率" in k and v is not None:
                    rp = k.split("[")[-1].rstrip("]") if "[" in k else None
                    rows.append({"date": str(d.date()), "symbol": code,
                                 "div_yield_pct": float(v), "report_period": rp})
        if (idx + 1) % 10 == 0:
            print(f"{idx+1}/{len(sel_dates)}", flush=True)
        time.sleep(4)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "div_cache.csv"), index=False)
    print(f"→ {os.path.join(OUT, 'div_cache.csv')} ({len(rows)} 行)", flush=True)


def divweight():
    """A: Top5 内股息率加权（等权对照 + 股息加权 + 秩加权 + 反股息控制组）。"""
    os.makedirs(OUT, exist_ok=True)
    divf = os.path.join(OUT, "div_cache.csv")
    if not os.path.exists(divf):
        raise SystemExit(f"缺少 {divf}，先运行: python scripts/lowvol_leg_enhance.py pull-div")
    close, openp, high, low, vol, amt, chg, dates, start_i, years, bad_syms = prepare()
    global YEARS
    YEARS = years
    div = pd.read_csv(divf)
    div["date"] = pd.to_datetime(div["date"])
    div_map = div.pivot_table(index="date", columns="symbol", values="div_yield_pct")
    print(f"股息率数据: {div_map.shape[0]} 日 × {div_map.shape[1]} 股（报告期口径）", flush=True)

    def cohorts(hold=30, mom=False):
        out = []
        for i in range(start_i, len(dates) - 1):
            if (i - start_i) % REBAL != 0:
                continue
            stdv = chg.iloc[max(0, i - 19):i + 1].std()
            amt_ok = amt.iloc[max(0, i - 19):i + 1].mean() > AMT_FLOOR
            pool = stdv[amt_ok].dropna()
            pool = pool[~pool.index.isin(bad_syms)]
            if mom:
                m = close.iloc[i] / close.iloc[max(0, i - 20)] - 1
                pool = pool[m.reindex(pool.index) > 0]
            pool = pool.nsmallest(5)
            d1 = dates[i + 1]
            j = min(i + hold, len(dates) - 1)
            codes, rets, divs = [], [], []
            for code in pool.index:
                entry = openp.loc[d1, code]
                exit_px = close.iloc[j][code]
                if pd.isna(entry) or entry <= 0 or pd.isna(exit_px):
                    continue
                codes.append(code)
                rets.append(exit_px / entry - 1 - COMMISSION)
                dy = np.nan
                if dates[i] in div_map.index and code in div_map.columns:
                    v = div_map.loc[dates[i], code]
                    dy = float(v) if not pd.isna(v) else np.nan
                divs.append(dy)
            if codes:
                out.append((d1, codes, rets, divs))
        return out

    def run(hold, mode, mom=False):
        crets = []
        for d1, codes, rets, divs in cohorts(hold, mom):
            dv = np.array([0.0 if (x is None or np.isnan(x)) else x for x in divs])
            if mode == "equal":
                w = np.full(len(rets), 1.0 / len(rets))
            elif mode == "div":
                w = dv / dv.sum() if dv.sum() > 0 else np.full(len(rets), 1.0 / len(rets))
            elif mode == "div_rank":
                if dv.max() > 0:
                    w = pd.Series(dv).rank(method="average").values
                    w = w / w.sum()
                else:
                    w = np.full(len(rets), 1.0 / len(rets))
            else:  # inv_div
                iv = np.where(dv > 0, 1.0 / np.maximum(dv, 1e-6), 1.0)
                w = iv / iv.sum()
            crets.append(float(np.dot(w, np.array(rets))))
        crets = np.array(crets)
        nav = np.prod(1 + crets)
        cum = np.cumprod(1 + crets)
        dd = (cum / np.maximum.accumulate(cum) - 1).min()
        return dict(n=len(crets), win=(crets > 0).mean() * 100,
                    ann=(nav ** (1 / years) - 1) * 100, dd=dd * 100, nav=nav)

    rows = []
    for mom, tag in [(False, "纯低波"), (True, "B+动量过滤")]:
        for hd in [20, 30]:
            for mode, label in [("equal", "等权"), ("div", "股息率加权"), ("div_rank", "股息秩加权"), ("inv_div", "反股息(控制)")]:
                s = run(hd, mode, mom)
                rows.append(dict(group=tag, hold=hd, mode=label, **s))
                print(f"{tag}/hold{hd} {label:<10} n={s['n']:3d} 胜率={s['win']:5.1f}% "
                      f"年化={s['ann']:+6.1f}% 回撤={s['dd']:6.1f}%", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "divweight_results.csv"), index=False)
    print(f"→ {os.path.join(OUT, 'divweight_results.csv')}", flush=True)


def winner():
    """最优参数（B：mom20cum>0 + hold30）详细输出：交易明细 / 逐年 / 严格模拟 / NAV 图。"""
    os.makedirs(OUT, exist_ok=True)
    close, openp, high, low, vol, amt, chg, dates, start_i, years, bad_syms = prepare()
    global YEARS
    YEARS = years
    kw = dict(vol_win=20, hold=30, mom_kind="cum", mom_win=20, mom_thresh=0.0)
    tr = gen_trades(close, openp, high, low, vol, amt, chg, dates, start_i, bad_syms, **kw)
    tr_base = gen_trades(close, openp, high, low, vol, amt, chg, dates, start_i, bad_syms,
                         vol_win=20, hold=30)
    tr_raw = gen_trades(close, openp, high, low, vol, amt, chg, dates, start_i, bad_syms,
                        vol_win=20, hold=30, use_filter=False)
    pd.DataFrame(tr).to_csv(os.path.join(OUT, "winner_trades.csv"), index=False)

    st, stb, strw = product_stats(tr), product_stats(tr_base), product_stats(tr_raw)
    print(f"最优 B: n={st['n']} 胜率={st['win']:.1f}% 年化={st['ann']:+.1f}% 回撤={st['dd']:.1f}%", flush=True)
    print(f"基线过滤: 年化={stb['ann']:+.1f}% 回撤={stb['dd']:.1f}% | 基线未过滤: 年化={strw['ann']:+.1f}% 回撤={strw['dd']:.1f}%", flush=True)
    # 动量过滤的实际替换: 每期低波Top5中有几只因负动量被替换
    replaced = []
    for i in range(start_i, len(dates) - 1):
        if (i - start_i) % REBAL != 0:
            continue
        stdv = chg.iloc[max(0, i - 19):i + 1].std()
        amt_ok = amt.iloc[max(0, i - 19):i + 1].mean() > AMT_FLOOR
        pool = stdv[amt_ok].dropna()
        pool = pool[~pool.index.isin(bad_syms)]
        top5 = set(pool.nsmallest(5).index)
        m = close.iloc[i] / close.iloc[max(0, i - 20)] - 1
        neg = set(pool[m.reindex(pool.index) <= 0].index)
        replaced.append(len(top5 & neg))
    replaced = np.array(replaced)
    print(f"每期低波Top5中被负动量过滤替换: 中位 {np.median(replaced):.0f} 只, 均值 {replaced.mean():.2f} 只, "
          f"有替换的期数 {(replaced > 0).sum()}/{len(replaced)}", flush=True)
    # 逐年 (乘积模型, 按 entry_date)
    df_tr = pd.DataFrame(tr)
    df_tr["entry_year"] = pd.to_datetime(df_tr["entry_date"]).dt.year
    yr_rows = []
    for y in range(START.year, dates[-1].year + 1):
        sub = df_tr[df_tr["entry_year"] == y]
        if len(sub):
            nav = np.prod(1 + sub["ret"].values / TOP_N)
            yr_rows.append(dict(year=y, n=len(sub), win=(sub["ret"] > 0).mean() * 100,
                                total=(nav - 1) * 100, mean=sub["ret"].mean() * 100))
    yr_df = pd.DataFrame(yr_rows).set_index("year")
    yr_df.to_csv(os.path.join(OUT, "winner_yearly.csv"))
    print("逐年:", {int(i): round(r["total"], 1) for i, r in yr_df.iterrows()}, flush=True)
    # 严格模拟
    strict_keys = [("B_mom20cum_hold30", tr), ("base_filtered", tr_base), ("base_raw", tr_raw)]
    for name, t in strict_keys:
        s = strict_sim(t, dates, close, openp, start_i, years)
        print(f"严格模拟 {name}: fills={s['fills']} skip={s['skipped']} 年化={s['ann']:+.1f}% "
              f"回撤={s['dd']:.1f}% 终值={s['final']:.3f}", flush=True)
        nav_df = pd.DataFrame({"date": [str(d.date()) for d in dates[start_i:]], "nav": s["nav"]})
        nav_df.to_csv(os.path.join(OUT, f"nav_strict_{name}.csv"), index=False)
    # 乘积模型 NAV 曲线 (等权 Top5 逐笔)
    curves = {}
    for name, t in [("B_mom20cum_hold30", tr), ("base_hold30_filtered", tr_base), ("base_hold30_raw", tr_raw)]:
        arr = np.array([x["ret"] for x in t])
        curves[name] = np.cumprod(1 + arr / TOP_N)
    maxlen = max(len(v) for v in curves.values())
    nav_df = pd.DataFrame({k: np.pad(v, (0, maxlen - len(v)), constant_values=np.nan)
                           for k, v in curves.items()})
    nav_df.to_csv(os.path.join(OUT, "nav_compare.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 5))
        for col, label, kw in [("B_mom20cum_hold30", "B: lowvol + mom20cum>0 (hold30)", {}),
                               ("base_hold30_filtered", "baseline filtered (hold30)", {}),
                               ("base_hold30_raw", "baseline unfiltered (hold30)", {"alpha": 0.6})]:
            ax.plot(nav_df.index, nav_df[col], label=label, **kw)
        ax.set_title("Low-Vol Leg: cumulative NAV per trade (K=5 equal slots, product model)")
        ax.set_xlabel("trade sequence (entry order)")
        ax.set_ylabel("cumulative NAV")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "nav_compare.png"), dpi=130)
        print(f"→ {os.path.join(OUT, 'nav_compare.png')}", flush=True)
    except ImportError:
        print("[warn] matplotlib 缺失，跳过图表", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "grid"
    YEARS = None
    t0 = time.time()
    {"selftest": selftest, "grid": grid, "pull-div": pull_div,
     "divweight": divweight, "winner": winner}[cmd]()
    print(f"用时 {time.time()-t0:.0f}s", flush=True)
