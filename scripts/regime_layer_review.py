# -*- coding: utf-8 -*-
r"""熊牛分层复验 (独立实现, issue #72)

任务:
  1) 独立复现参考实现 (scripts/regime_layers.py) 的分层结果, 口径:
     分层: 涨停家数5日均 lu_ma5, 熊<15 / 平15-50 / 牛>50
     打板腿B / 反转腿A, 次日开盘入场, 持5日收盘卖出
  2) 阈值网格搜索 (t1, t2), 赚钱优先
  3) 反转腿平市开关分析 (含入场 0.97 过滤器与门阈值敏感性诊断)
  4) 各腿各市仓位建议 (半凯利, 含并发持仓估算)

数据: D:\tsp-data\kline_daily_enriched (日线分区 parquet)
数据窗口说明: 该数据 2026-07-14..2026-11-05 区间绝大多数分区每天仅1行(数据缺口),
  与参考实现一致, 有效研究窗口取 2022-08-01..2026-07-13。
输出: output/regime_layer_review/*.csv + stdout 表格

免责声明: 历史模拟, 不代表未来表现, 不构成投资建议。
"""
import glob
import os
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ----------------------------------------------------------------------------
# 配置
# ----------------------------------------------------------------------------
DATA = r"D:\tsp-data\kline_daily_enriched"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "output", "regime_layer_review")
os.makedirs(OUT, exist_ok=True)

LOAD_START = "2021-01-01"    # 行情加载起点 (滚动热身)
LOAD_END = "2026-11-30"      # 行情加载终点 (2026-12-01 分区仅49行为不完整快照, 排除)
REF_START = "2022-08-01"     # 信号起点 (与参考实现一致)
REF_ENTRY_END = "2026-07-12"  # 入场终点 (参考实现 dates[:-1] 的最后一天)
REF_EXIT_CAP = "2026-07-13"   # 出场截断日 (参考实现 len(dates)-1)
EXT_END = "2026-11-20"       # 扩展窗口信号终点 (数据缺口后残余数据检查用)
HOLD = 5                     # 持5日

T1_GRID = [5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40]
T2_GRID = [25, 30, 35, 40, 45, 50, 60, 70, 80, 100]
DEFAULT_T1, DEFAULT_T2 = 15, 50

CACHE_DIR = os.environ.get("REGIME_CACHE_DIR", "")
COST_RT = 0.003  # 单笔往返成本(佣金+印花+滑点) 用于组合曲线

t0 = time.time()


def log(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------
# 1. 行情加载 (与参考实现同口径: close=last, open=first, volume=sum)
# ----------------------------------------------------------------------------
def load_pivots():
    cache = os.path.join(CACHE_DIR, "pivots.parquet") if CACHE_DIR else ""
    if cache and os.path.exists(cache):
        store = pd.read_parquet(cache)
        log(f"[load] cache hit {cache}")
        return store["close"].unstack(), store["open"].unstack(), store["volume"].unstack()
    parts = sorted(glob.glob(os.path.join(DATA, "date=*")))
    frames = []
    for p in parts:
        d = os.path.basename(p).split("=")[1]
        if d < LOAD_START or d > LOAD_END:
            continue
        for f in glob.glob(os.path.join(p, "*.parquet")):
            frames.append(
                pq.read_table(f, columns=["symbol", "date", "open", "high", "low", "close", "volume"]).to_pandas()
            )
    log(f"[load] {len(frames)} partitions -> {sum(len(f) for f in frames)} rows, {time.time()-t0:.0f}s")
    raw = pd.concat(frames, ignore_index=True)
    close = raw.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    openp = raw.pivot_table(index="date", columns="symbol", values="open", aggfunc="first")
    vol = raw.pivot_table(index="date", columns="symbol", values="volume", aggfunc="sum")
    for df in (close, openp, vol):
        df.index = pd.to_datetime(df.index)
    close = close.sort_index(); openp = openp.sort_index(); vol = vol.sort_index()
    if cache:
        pd.DataFrame({"close": close.stack(), "open": openp.stack(), "volume": vol.stack()}).to_parquet(cache)
        log(f"[load] pivots cached -> {cache}")
    return close, openp, vol


close, openp, vol = load_pivots()
dates = close.index
log(f"[load] {dates[0].date()} .. {dates[-1].date()}, {close.shape[1]} symbols, {time.time()-t0:.0f}s")

# 数据缺口检查
cov = close.notna().sum(axis=1)
gap = cov[(cov.index > pd.Timestamp("2026-07-13")) & (cov.index < pd.Timestamp("2026-11-06"))]
log(f"[data] 2026-07-14..2026-11-05 每日有行情股票数: 最小{gap.min()} 最大{gap.max()} "
    f"(数据缺口, 该区间不可用; 有效窗口 2022-08-01..2026-07-13)")

# ----------------------------------------------------------------------------
# 2. 因子与信号 (与参考实现同口径)
# ----------------------------------------------------------------------------
chg = close.pct_change(fill_method=None)
first_board = (chg.shift(1) >= 0.098) & (chg.shift(2) < 0.098) & (openp.shift(1) < close.shift(1))
pullback = (chg < 0.098) & (chg >= -0.05) & (chg <= 0.03)
v5 = vol.rolling(5).mean()
shrink = vol < v5 * 0.8
mild = (chg >= -0.03) & (chg <= 0.03)
lu_mkt = (chg >= 0.098).sum(axis=1)          # 当日涨停家数
lu_ma5 = lu_mkt.rolling(5).mean()            # 5日均
emo = 1.0 + (lu_ma5 >= 8) + (lu_ma5 >= 15) + (lu_ma5 >= 30)
hot = 1.0 + (lu_mkt >= 30) + (lu_mkt >= 60)
score = shrink.astype(float) * 4 + mild.astype(float) * 4
score = score.add(emo, axis=0).add(hot, axis=0)
trading = vol.notna() & (vol > 0)
cont = trading.rolling(10).min().astype(bool)
sigB = first_board & pullback & (score >= 12) & cont & trading
ret15 = close / close.shift(15) - 1
volr = vol / v5
sigA = (ret15 <= -0.25) & (volr >= 1.5) & (close > close.shift(1)) & cont & trading & (close > 2.0)
log(f"[signals] computed, {time.time()-t0:.0f}s")

# ----------------------------------------------------------------------------
# 3. 逐笔交易收集 (信号日 i -> 次日开盘入场, 持5日收盘出场)
#    a_gate: A腿入场门 = 入场价须 ≤ 信号日收盘*gate_mult (参考实现 gate_mult=0.97)
#    keep_flag: 保留 A 腿 gate_pass 标记 (诊断用)
#    full_hold: 要求完整持5日 (i+6 存在); False 时按参考实现用 exit_cap 截断
# ----------------------------------------------------------------------------
def collect_trades(entry_lo, entry_hi, a_gate=True, gate_mult=0.97, full_hold=True,
                   exit_cap=None, keep_flag=False):
    lo_i = int(dates.searchsorted(pd.Timestamp(entry_lo)))
    hi_i = int(dates.searchsorted(pd.Timestamp(entry_hi), side="right")) - 1
    cap_j = int(dates.searchsorted(pd.Timestamp(exit_cap), side="right")) - 1 if exit_cap else len(dates) - 1
    rows = []
    for i in range(lo_i, min(hi_i, len(dates) - 2) + 1):
        j = i + 1 + HOLD
        if full_hold:
            if j >= len(dates):
                continue
        else:
            j = min(j, cap_j)
        s = sigB.iloc[i]
        s = s[s]
        for c_ in s.index:
            e = openp.iloc[i + 1][c_]
            if pd.isna(e) or e <= 0:
                continue
            x = close.iloc[j][c_]
            if pd.isna(x) or x <= 0:
                continue
            rows.append({"date": dates[i], "i": i, "leg": "B", "ret": x / e - 1, "exit_date": dates[j],
                         "lu5": lu_ma5.iloc[i]})
        s = sigA.iloc[i]
        s = s[s]
        for c_ in s.index:
            lim = close.iloc[i][c_] * gate_mult
            e = openp.iloc[i + 1][c_]
            if pd.isna(e) or e <= 0:
                continue
            passed = bool(e <= lim)
            if a_gate and not passed:
                continue
            x = close.iloc[j][c_]
            if pd.isna(x) or x <= 0:
                continue
            row = {"date": dates[i], "i": i, "leg": "A", "ret": x / e - 1, "exit_date": dates[j],
                   "lu5": lu_ma5.iloc[i]}
            if keep_flag:
                row["gate_pass"] = passed
            rows.append(row)
    return pd.DataFrame(rows)


def label_regimes(df, t1, t2):
    v = df["i"].map(lambda i: lu_ma5.iloc[i])
    return np.select([v < t1, v >= t2], ["熊", "牛"], default="平")


def cell_stats(df, t1, t2):
    lab = label_regimes(df, t1, t2)
    d2 = df.assign(regime=lab)
    out = {}
    for reg in ["熊", "平", "牛"]:
        for leg in ["B", "A"]:
            sub = d2[(d2.regime == reg) & (d2.leg == leg)]
            n = len(sub)
            mu = float(sub.ret.mean()) if n else np.nan
            sd = float(sub.ret.std(ddof=1)) if n > 1 else np.nan
            win = float((sub.ret > 0).mean()) if n else np.nan
            out[(reg, leg)] = dict(n=n, win=win, mu=mu, sd=sd, total=(n * mu) if n else 0.0)
    return out


def fmt_pct(x, digits=2):
    return "    nan" if (x is None or (isinstance(x, float) and np.isnan(x))) else f"{x*100:+{digits}.{digits}f}%"


def print_cell_table(stats, title=""):
    if title:
        log(title)
    log("  腿   市  n    胜率   均笔   标准差  t值   合计收益")
    for leg in ["B", "A"]:
        for reg in ["熊", "平", "牛"]:
            st = stats[(reg, leg)]
            n = st["n"]
            if n == 0:
                log(f"  {leg}腿 {reg}市:   0 信号")
                continue
            tval = st["mu"] / (st["sd"] / np.sqrt(n)) if st["sd"] else np.nan
            log(f"  {leg}腿 {reg}市: {n:<4} {st['win']*100:5.1f}% {fmt_pct(st['mu'],2)} {fmt_pct(st['sd'],2)} "
                f"{tval:5.2f} {fmt_pct(st['total'],0)}")


# ----------------------------------------------------------------------------
# 4. 复现 (参考窗口, 与参考实现完全同口径: 入场≤07-12, 出场截断到07-13)
# ----------------------------------------------------------------------------
ref_tr = collect_trades(REF_START, REF_ENTRY_END, a_gate=True, full_hold=False, exit_cap=REF_EXIT_CAP)
ndays = int(dates.searchsorted(pd.Timestamp(REF_ENTRY_END), side="right")) - int(dates.searchsorted(pd.Timestamp(REF_START)))
log("=" * 78)
log(f"【复现】参考窗口 2022-08-01..2026-07-13 ({ndays}个信号日), 分层 15/50, 与参考实现同口径")
st_ref = cell_stats(ref_tr, DEFAULT_T1, DEFAULT_T2)
print_cell_table(st_ref)
expect = {("平", "B"): (35, 0.571, 0.0840), ("牛", "B"): (626, 0.690, 0.0500),
          ("平", "A"): (16, 0.375, -0.0535), ("牛", "A"): (100, 0.550, 0.0577)}
ok = True
for k, (n_e, w_e, m_e) in expect.items():
    s = st_ref[k]
    same = (s["n"] == n_e and abs(s["win"] - w_e) < 0.001 and abs(s["mu"] - m_e) < 0.0006)
    ok &= same
    log(f"  {k[0]}市{k[1]}腿: n={s['n']} 胜率{s['win']*100:.1f}% 均笔{fmt_pct(s['mu'],2)} "
        f"(issue: {n_e}/{w_e*100:.1f}%/{m_e*100:+.2f}%) -> {'一致' if same else '不一致!'}")
log(f"  复现结论: {'✅ 与 issue #72 完全一致' if ok else '❌ 存在差异, 需排查'}")
ref_tr = ref_tr.assign(regime=label_regimes(ref_tr, DEFAULT_T1, DEFAULT_T2))
ref_tr.to_csv(os.path.join(OUT, "trades_reference_window.csv"), index=False)

# 市场状态天数分布
log("-- 分层状态天数分布 (信号窗口):")
for t1, t2 in [(15, 50), (15, 60), (15, 80), (35, 80)]:
    v = lu_ma5[(lu_ma5.index >= pd.Timestamp(REF_START)) & (lu_ma5.index <= pd.Timestamp(REF_ENTRY_END))]
    n = {"熊": int((v < t1).sum()), "平": int(((v >= t1) & (v < t2)).sum()), "牛": int((v >= t2).sum())}
    log(f"    ({t1},{t2}): 熊{n['熊']}天 平{n['平']}天 牛{n['牛']}天")

# B平 离群检查
log("-- B腿平市 35 笔按收益排序的前5笔 (检查均值是否由离群驱动):")
b_ping = ref_tr[(ref_tr.leg == "B") & (ref_tr.regime == "平")].sort_values("ret", ascending=False)
for r in b_ping.head(5).itertuples():
    log(f"    {r.date.date()} -> {r.exit_date.date()}  ret={r.ret*100:+.1f}%  lu5={r.lu5:.1f}")

# ----------------------------------------------------------------------------
# 5. 扩展窗口检查 (数据缺口后的残余数据)
# ----------------------------------------------------------------------------
ext_tr = collect_trades(REF_START, EXT_END, a_gate=True, full_hold=True)
n_new = len(ext_tr) - len(ref_tr)
log("=" * 78)
log(f"【扩展窗口检查】2022-08-01..{EXT_END} (满5日持仓): 共{len(ext_tr)}笔, 其中2026-07-13之后新增 {n_new} 笔")
log("  => 数据缺口(07-14..11-05)导致扩展窗口无增量信号, 后续分析全部基于参考窗口。")

# ----------------------------------------------------------------------------
# 6. 细桶分析: lu_ma5 分段 × 腿 (A腿分 有过滤/无过滤)
# ----------------------------------------------------------------------------
trA_ng = collect_trades(REF_START, REF_ENTRY_END, a_gate=False, keep_flag=True,
                        full_hold=False, exit_cap=REF_EXIT_CAP)
trA_ng = trA_ng[trA_ng.leg == "A"].reset_index(drop=True)
BUCKETS = [(-1, 8), (8, 12), (12, 15), (15, 20), (20, 25), (25, 30), (30, 35), (35, 40),
           (40, 50), (50, 60), (60, 80), (80, 1e9)]
log("=" * 78)
log("【细桶分析】lu_ma5 分段 × 腿 (参考窗口; A腿: 有0.97过滤 / 无过滤)")
log("  lu_ma5      B腿n   B均笔    B合计    A过滤n  A过滤均笔  A无过滤n  A无过滤均笔")
buck_rows = []
for lo, hi in BUCKETS:
    v = ref_tr["i"].map(lambda i: lu_ma5.iloc[i])
    vA = trA_ng["i"].map(lambda i: lu_ma5.iloc[i])
    tag = f"[{lo if lo>0 else 0},{'inf' if hi>=1e9 else hi})"
    b = ref_tr[(ref_tr.leg == "B") & (v >= lo) & (v < hi)]
    a = ref_tr[(ref_tr.leg == "A") & (v >= lo) & (v < hi)]
    a0 = trA_ng[(vA >= lo) & (vA < hi)]
    nb, nA, nA0 = len(b), len(a), len(a0)
    mb = float(b.ret.mean()) if nb else np.nan
    mA = float(a.ret.mean()) if nA else np.nan
    mA0 = float(a0.ret.mean()) if nA0 else np.nan
    log(f"  {tag:<12} {nb:<5} {fmt_pct(mb):>9} {fmt_pct(nb*mb if nb else 0,0):>8} "
        f"{nA:<7} {fmt_pct(mA):>10} {nA0:<9} {fmt_pct(mA0)}")
    buck_rows.append(dict(lo=lo if lo > 0 else 0, hi=None if hi >= 1e9 else hi,
                          B_n=nb, B_mu=mb, B_total=(nb * mb) if nb else 0.0,
                          A_gate_n=nA, A_gate_mu=mA, A_gate_total=(nA * mA) if nA else 0.0,
                          A_nogate_n=nA0, A_nogate_mu=mA0, A_nogate_total=(nA0 * mA0) if nA0 else 0.0))
pd.DataFrame(buck_rows).to_csv(os.path.join(OUT, "buckets.csv"), index=False)

# ----------------------------------------------------------------------------
# 7. 阈值网格搜索 (赚钱优先)
#    门控规则: 某格 (腿×市) 开启当且仅当 n>=NMIN 且 (均笔>0 [rule=pos] 或 均笔-1.645*SE>0 [rule=ci])
#    得分 = 所有开启格的 n*均笔 之和
# ----------------------------------------------------------------------------
def gated_pnl(stats, leg=None, rule="pos", nmin=20):
    total, n_on = 0.0, 0
    for (reg, lg), st in stats.items():
        if leg and lg != leg:
            continue
        if st["n"] < nmin:
            continue
        pos = st["mu"] > 0
        ci = bool(st["sd"]) and (st["mu"] - 1.645 * st["sd"] / np.sqrt(st["n"]) > 0)
        on = pos if rule == "pos" else (pos and ci)
        if on:
            total += st["total"]
            n_on += 1
    return total, n_on


def run_grid(trades, t1s, t2s, label):
    rows = []
    for t1 in t1s:
        for t2 in t2s:
            if t1 >= t2:
                continue
            st = cell_stats(trades, t1, t2)
            cb, onb = gated_pnl(st, leg="B", rule="pos")
            ca, ona = gated_pnl(st, leg="A", rule="pos")
            cc, _ = gated_pnl(st, rule="pos")
            cb2, onb2 = gated_pnl(st, leg="B", rule="ci")
            ca2, ona2 = gated_pnl(st, leg="A", rule="ci")
            cc2, _ = gated_pnl(st, rule="ci")
            rows.append(dict(t1=t1, t2=t2, pnl_b=cb, pnl_a=ca, pnl_comb=cc,
                             pnl_b_ci=cb2, pnl_a_ci=ca2, pnl_comb_ci=cc2,
                             on_b=onb, on_a=ona))
    g = pd.DataFrame(rows)
    g.to_csv(os.path.join(OUT, f"threshold_grid_{label}.csv"), index=False)
    return g


def show_top(g, cols, title, n=8):
    log(f"-- {title}")
    for col in cols:
        top = g.sort_values(col, ascending=False).head(n)
        log(f"   按 {col}: " + ", ".join(f"({int(r.t1)},{int(r.t2)})={r[col]*100:.0f}%" for _, r in top.iterrows()))
        best = g.loc[g[col].idxmax()]
        log(f"    最优 ({int(best.t1)},{int(best.t2)}): B开格{best.on_b} A开格{best.on_a} 合计{best[col]*100:.0f}%")


log("=" * 78)
log("【阈值网格】参考窗口 (A腿按参考0.97过滤), 门控 = n>=20 且 均笔>0 (pos) 或 均笔-1.645SE>0 (ci)")
g = run_grid(ref_tr, T1_GRID, T2_GRID, "ref")
show_top(g, ["pnl_comb", "pnl_b", "pnl_a"], "赚钱优先排名(pos门控)")
show_top(g, ["pnl_comb_ci"], "赚钱优先排名(ci门控, 更严)")
p15 = gated_pnl(st_ref, rule="pos")
p15c = gated_pnl(st_ref, rule="ci")
log(f"  基线 (15,50): 组合pos门控合计 {p15[0]*100:.0f}% ({p15[1]}格), 组合ci门控合计 {p15c[0]*100:.0f}% ({p15c[1]}格)")
rank15 = g["pnl_comb"].rank(ascending=False, method="min").loc[(g.t1 == 15) & (g.t2 == 50)].iloc[0]
log(f"  (15,50) 组合pos得分排名: 第 {int(rank15)} / {len(g)}")

log("-- 局部敏感性 (t1=15 固定, 扫 t2):")
for _, r in g[(g.t1 == 15)].sort_values("t2").iterrows():
    log(f"    (15,{int(r.t2)}): B={r.pnl_b*100:.0f}% A={r.pnl_a*100:.0f}% 组合={r.pnl_comb*100:.0f}% "
        f"[B开格{int(r.on_b)} A开格{int(r.on_a)}] 组合ci={r.pnl_comb_ci*100:.0f}%")
log("-- 局部敏感性 (t2=50 固定, 扫 t1):")
for _, r in g[(g.t2 == 50)].sort_values("t1").iterrows():
    log(f"    ({int(r.t1)},50): B={r.pnl_b*100:.0f}% A={r.pnl_a*100:.0f}% 组合={r.pnl_comb*100:.0f}% "
        f"[B开格{int(r.on_b)} A开格{int(r.on_a)}]")

# 无过滤 A 腿的网格 (改造建议场景)
comb_ng = pd.concat([ref_tr[ref_tr.leg == "B"], trA_ng], ignore_index=True)
g2 = run_grid(comb_ng, T1_GRID, T2_GRID, "ref_nogateA")
show_top(g2, ["pnl_comb"], "A腿无0.97过滤时的网格 (改造建议场景)", n=5)

# lu_mkt 当日值 vs 5日均 对比
def cell_stats_mkt(df, t1, t2):
    v = df["i"].map(lambda i: lu_mkt.iloc[i])
    lab = np.select([v < t1, v >= t2], ["熊", "牛"], default="平")
    d2 = df.assign(regime=lab)
    out = {}
    for reg in ["熊", "平", "牛"]:
        for leg in ["B", "A"]:
            sub = d2[(d2.regime == reg) & (d2.leg == leg)]
            n = len(sub)
            mu = float(sub.ret.mean()) if n else np.nan
            sd = float(sub.ret.std(ddof=1)) if n > 1 else np.nan
            out[(reg, leg)] = dict(n=n, win=(float((sub.ret > 0).mean()) if n else np.nan), mu=mu, sd=sd,
                                   total=(n * mu) if n else 0.0)
    return out


rows = []
for t1 in T1_GRID:
    for t2 in T2_GRID:
        if t1 >= t2:
            continue
        st = cell_stats_mkt(ref_tr, t1, t2)
        cb, onb = gated_pnl(st, leg="B", rule="pos")
        ca, ona = gated_pnl(st, leg="A", rule="pos")
        cc, _ = gated_pnl(st, rule="pos")
        rows.append(dict(t1=t1, t2=t2, pnl_b=cb, pnl_a=ca, pnl_comb=cc, on_b=onb, on_a=ona))
gm = pd.DataFrame(rows)
gm.to_csv(os.path.join(OUT, "threshold_grid_mkt_ref.csv"), index=False)
log("-- 同日涨停家数(lu_mkt)当日值分层 vs 5日均分层 (同网格):")
show_top(gm, ["pnl_comb"], "lu_mkt 当日值", n=3)

# ----------------------------------------------------------------------------
# 8. 反转腿入场门诊断 (gate_mult 敏感性 + 平市开关)
# ----------------------------------------------------------------------------
log("=" * 78)
log("【反转腿入场门诊断】A腿入场门 入场≤信号日收盘*gate_mult, gate_mult ∈ {0.97(参考), 1.00, 1.03, 无门}")
for gm_ in [0.97, 1.00, 1.03, None]:
    if gm_ is None:
        tr = trA_ng
        name = "无门"
    else:
        tr = collect_trades(REF_START, REF_ENTRY_END, a_gate=True, gate_mult=gm_,
                            full_hold=False, exit_cap=REF_EXIT_CAP)
        name = f"x{gm_}"
    st = cell_stats(tr[tr.leg == "A"], DEFAULT_T1, DEFAULT_T2)
    parts_ = []
    for reg in ["平", "牛"]:
        s = st[(reg, "A")]
        parts_.append(f"{reg}市 n={s['n']} 均笔{fmt_pct(s['mu'])} 胜率{(s['win']*100 if s['n'] else 0):.0f}%")
    log(f"  门={name:<6} 总n={len(tr[tr.leg=='A']):<4} | " + " | ".join(parts_))

# 被门挡掉 vs 放行 (参考门 0.97)
gp = trA_ng["gate_pass"].astype(bool).to_numpy()
ok_set = trA_ng[gp]
rej_set = trA_ng[~gp]
log(f"  参考门(0.97): 放行 {len(ok_set)} 笔 均笔{fmt_pct(float(ok_set.ret.mean()))} "
    f"中位{fmt_pct(float(ok_set.ret.median()))} | 挡掉 {len(rej_set)} 笔 ({len(rej_set)/len(trA_ng)*100:.0f}%) "
    f"被挡信号若入场 均笔{fmt_pct(float(rej_set.ret.mean()))} 中位{fmt_pct(float(rej_set.ret.median()))}")
v = trA_ng["i"].map(lambda i: lu_ma5.iloc[i])
lab = np.select([v < 15, v >= 50], ["熊", "牛"], default="平")
for reg in ["熊", "平", "牛"]:
    sub = trA_ng[lab == reg]
    gpsub = sub["gate_pass"].astype(bool).to_numpy()
    sub_ok = sub[gpsub]
    sub_rej = sub[~gpsub]
    log(f"    {reg}市: 全部 n={len(sub)} 均笔{fmt_pct(float(sub.ret.mean()) if len(sub) else np.nan)} "
        f"σ{fmt_pct(float(sub.ret.std()) if len(sub) > 1 else np.nan,1)} | "
        f"放行 n={len(sub_ok)} 均笔{fmt_pct(float(sub_ok.ret.mean()) if len(sub_ok) else np.nan)} | "
        f"被挡 n={len(sub_rej)} 均笔{fmt_pct(float(sub_rej.ret.mean()) if len(sub_rej) else np.nan)}")
log("  -- 无门A腿逐年 (稳健性检查):")
for y, sub in trA_ng.groupby(trA_ng.date.dt.year):
    log(f"     {y}: n={len(sub)} 均笔{fmt_pct(float(sub.ret.mean()))} 胜率{(sub.ret > 0).mean()*100:.0f}% "
        f"中位{fmt_pct(float(sub.ret.median()))}")
log("  -- 无门A腿 牛市(lu_ma5>=50) 逐年:")
v = trA_ng["i"].map(lambda i: lu_ma5.iloc[i])
for y, sub in trA_ng[v >= 50].groupby(trA_ng[v >= 50].date.dt.year):
    log(f"     {y}: n={len(sub)} 均笔{fmt_pct(float(sub.ret.mean()))} 胜率{(sub.ret > 0).mean()*100:.0f}% "
        f"中位{fmt_pct(float(sub.ret.median()))}")

# ----------------------------------------------------------------------------
# 9. 半窗口稳定性
# ----------------------------------------------------------------------------
def halves(trades, split="2024-06-30"):
    return trades[trades.date <= pd.Timestamp(split)], trades[trades.date > pd.Timestamp(split)]


def stability_report(trades, t1, t2, nmin_cell=8, title=""):
    h1, h2 = halves(trades)
    log(f"-- 稳定性 ({t1},{t2}) {title}: 前半 2022-08..2024-06 (n={len(h1)}), 后半 2024-07..2026-07 (n={len(h2)})")
    for leg in ["B", "A"]:
        for reg in ["熊", "平", "牛"]:
            s1 = cell_stats(h1, t1, t2)[(reg, leg)]
            s2 = cell_stats(h2, t1, t2)[(reg, leg)]
            n1, n2 = s1["n"], s2["n"]
            tag = ""
            if n1 >= nmin_cell and n2 >= nmin_cell:
                tag = "一致正" if (s1["mu"] > 0 and s2["mu"] > 0) else ("一致负" if (s1["mu"] < 0 and s2["mu"] < 0) else "符号翻转")
            log(f"    {leg}腿 {reg}市: 前半 n={n1} 均笔{fmt_pct(s1['mu'])} | 后半 n={n2} 均笔{fmt_pct(s2['mu'])}  {tag}")


log("=" * 78)
stability_report(ref_tr, DEFAULT_T1, DEFAULT_T2, title="(基线)")
stability_report(ref_tr, 15, 80)
stability_report(ref_tr, 35, 80)
log("-- 无过滤A腿 稳定性 (15,50):")
stability_report(trA_ng, DEFAULT_T1, DEFAULT_T2, title="(A无过滤)")

# ----------------------------------------------------------------------------
# 10. 仓位建议 (半凯利, 小样本减半)
# ----------------------------------------------------------------------------
def sizing_table(trades, t1, t2, nmin=20, cap=0.25, n_small=60):
    st = cell_stats(trades, t1, t2)
    rows = []
    log("=" * 78)
    log(f"【仓位建议】分层 ({t1},{t2}), 参考窗口: 半凯利 f=mu/(2*sigma^2) 上限{cap*100:.0f}%/笔, "
        f"n<{n_small} 再减半; mu<=0 或 n<{nmin} -> 0")
    log("  腿   市   n    均笔    标准差   半凯利  建议/笔  建议(小样本折减)  等风险2% 预计并发  预计占用")
    for leg in ["B", "A"]:
        for reg in ["熊", "平", "牛"]:
            s = st[(reg, leg)]
            n, mu, sd = s["n"], s["mu"], s["sd"]
            half = (mu / (2 * sd ** 2)) if (n and sd and sd > 0) else 0.0
            rec = 0.0
            if n >= nmin and mu > 0 and half > 0:
                rec = min(half, cap)
            adj = rec * (0.5 if 0 < n < n_small else 1.0)
            eqr = min(cap, 0.02 / sd) if (sd and sd > 0) else 0.0
            conc = HOLD * n / ndays if ndays else 0.0
            usage = adj * conc
            rows.append(dict(leg=leg, regime=reg, n=n, mu=mu, sd=sd, half_kelly=half, rec=rec, rec_adj=adj,
                             eq_risk=eqr, concurrent=conc, usage=usage))
            log(f"  {leg}腿 {reg}市: {n:<4} {fmt_pct(mu)} {fmt_pct(sd)} {half*100:6.1f}% {rec*100:6.1f}% "
                f"{adj*100:6.1f}%  {eqr*100:6.1f}%  {conc:6.2f}笔  {usage*100:6.1f}%")
    return pd.DataFrame(rows)


sz = sizing_table(ref_tr, DEFAULT_T1, DEFAULT_T2)
sz.to_csv(os.path.join(OUT, "sizing_15_50.csv"), index=False)
log("")
sz2 = sizing_table(ref_tr, 35, 80)
sz2.to_csv(os.path.join(OUT, "sizing_35_80.csv"), index=False)

# ----------------------------------------------------------------------------
# 11. 组合简化净值 (门控后按仓位加权, 逐日按出场计; 可加成本)
# ----------------------------------------------------------------------------
def combo_curve(trades, t1, t2, nmin=20, cap=0.25, rule="pos", cost=0.0, n_small=None):
    st = cell_stats(trades, t1, t2)
    lab = label_regimes(trades, t1, t2)
    d2 = trades.assign(regime=lab)
    pnls = []
    n_used = 0
    for (reg, leg), s in st.items():
        if s["n"] < nmin or not s["sd"]:
            continue
        if rule == "ci" and (s["mu"] - 1.645 * s["sd"] / np.sqrt(s["n"]) <= 0):
            continue
        if s["mu"] <= 0:
            continue
        f = min(s["mu"] / (2 * s["sd"] ** 2), cap)
        if n_small and s["n"] < n_small:
            f *= 0.5
        sub = d2[(d2.regime == reg) & (d2.leg == leg)]
        n_used += len(sub)
        pnls.append(pd.Series((sub.ret.to_numpy() - cost) * f,
                              index=pd.to_datetime(sub.exit_date.to_numpy())))
    if not pnls:
        return None
    daily = pd.concat(pnls).groupby(level=0).sum().sort_index()
    nav = (1 + daily).cumprod()
    sharpe = daily.mean() / daily.std() * np.sqrt(252) if daily.std() > 0 else np.nan
    mdd = (nav / nav.cummax() - 1).min()
    elapsed = (pd.Timestamp(REF_EXIT_CAP) - pd.Timestamp(REF_START)).days
    ann = nav.iloc[-1] ** (365.25 / elapsed) - 1
    return dict(total=nav.iloc[-1] - 1, ann=ann, sharpe=sharpe, mdd=mdd, n_trades=n_used)


log("=" * 78)
log("【组合简化净值】门控+仓位加权, 逐日按出场计入 (上限估计, 不含税费/滑点冲击)")
for name, kw in [("(15,50) pos门控", dict(t1=15, t2=50)),
                 ("(15,50) pos门控+小样本折减", dict(t1=15, t2=50, n_small=60)),
                 ("(15,50) ci门控", dict(t1=15, t2=50, rule="ci")),
                 ("(35,80) pos门控", dict(t1=35, t2=80))]:
    c0 = combo_curve(ref_tr, cost=0.0, **kw)
    if c0:
        log(f"  {name:<26} 总收益{fmt_pct(c0['total'],1)} 年化{fmt_pct(c0['ann'],1)} Sharpe {c0['sharpe']:.2f} "
            f"最大回撤{fmt_pct(c0['mdd'],1)} 笔数{c0['n_trades']}")
        c1 = combo_curve(ref_tr, cost=COST_RT, **kw)
        if c1:
            log(f"    +往返成本0.3%/笔           总收益{fmt_pct(c1['total'],1)} 年化{fmt_pct(c1['ann'],1)} "
                f"Sharpe {c1['sharpe']:.2f} 最大回撤{fmt_pct(c1['mdd'],1)}")

log(f"\n总用时 {time.time()-t0:.0f}s, 输出目录: {OUT}")
