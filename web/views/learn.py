"""学习模式：结合本次真实回测的结果，讲清每一步在做什么、怎么算、错在哪。

所有「实际计算结果」都从 trace 里取真实数字，公式旁边的示例也是这只股票这一天的真实价格，
不使用编造的示例数据。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

import config
from engine import data_audit as da
from web.views.common import df_show, fmt_pct, load_run, page_header, pick_run

STEPS = ["数据读取", "股票池筛选", "因子计算", "选股信号", "交易订单",
         "成交撮合", "持仓变化", "资金与净值", "绩效评价"]

KNOW = {
    "数据读取": {
        "what": "把数据仓里的日线（后复权价、复权因子、成交额）读成「日期 × 证券」的数组，"
                "并额外向前多取 400 个自然日作为预热期。",
        "why": "回测起点那天如果要算 60 日动量，就必须有起点之前的 60 个交易日；"
               "不预热会让策略在最初几个月因为没有历史数据而空仓，收益曲线失真。",
        "data": "data/warehouse/ods_daily（后复权价）、dim_adj_factor（复权因子）、"
                "dim_trade_calendar（交易日历）、dim_stock（上市/退市日）。",
        "formula": "真实价(t) = 后复权价(t) ÷ 复权因子(t)；矩阵形状 = 交易日数 × 标的数。",
        "mistake": "常见错误：用前复权数据增量拼接。前复权价会在每次分红后整体改动，"
                   "只追加新数据会造成「前半段旧口径、后半段新口径」，收益率悄悄失真。"
                   "本平台统一存后复权价，从根上避免这个问题。",
    },
    "股票池筛选": {
        "what": "在每个调仓日，对全市场逐条过滤：当日有行情 → 已上市且在存续期 → 上市满 N 日 → "
                "20 日均成交额达标 → 价格达标 → 剔除 ST。",
        "why": "不筛选会把停牌股、次新股、仙股、ST 股都纳入，回测结果无法在真实交易中复现。",
        "data": "当日行情有效性、上市/退市日期、20 日均成交额、真实价格、风险警示状态。",
        "formula": "可交易(t) = 有行情 ∧ 已上市 ∧ 上市天数 ≥ N ∧ 20日均额 ≥ 阈值 ∧ 真实价 ≥ 阈值 ∧ ¬ST。",
        "mistake": "常见错误：用今天的股票列表回溯历史（幸存者偏差）。退市股被排除后，"
                   "历史收益会被系统性高估，小市值策略可虚高 10 个百分点以上。",
    },
    "因子计算": {
        "what": "在通过筛选的标的上计算一个数值（因子），例如过去 60 日涨幅、波动率、是否站上均线。",
        "why": "因子就是把「选股想法」变成可排序的数字；排序后才能挑出最符合想法的一批股票。",
        "data": "后复权收盘价序列（用后复权价算收益率才不受除权缺口干扰）。",
        "formula": "动量 = 收盘(t) ÷ 收盘(t−N) − 1；低波动 = 日收益标准差；"
                   "趋势 = 收盘(t) ÷ MA(N) 且动量为正。",
        "mistake": "常见错误：用不复权价算动量。除权日价格会跳空，等于把「分红送转」误判成暴跌，"
                   "因子值严重失真。",
    },
    "选股信号": {
        "what": "按因子得分从高到低取前 N 只，等权配置，单票不超过上限，得到目标权重。",
        "why": "把排序结果转成「买什么、各买多少」，同时用单票上限控制集中度风险。",
        "data": "因子得分、持仓数量、单票上限。",
        "formula": "权重 = min(1 ÷ N, 单票上限)；信号在 T 日收盘生成，T+1 开盘执行。",
        "mistake": "常见错误：T 日收盘算信号、T 日收盘价成交（未来函数）。"
                   "本平台强制 T+1 开盘成交，信号与成交严格分离。",
    },
    "交易订单": {
        "what": "把目标权重换算成股数：先卖后买，按 100 股整手取整，检查涨停/跌停/停牌/T+1/资金。",
        "why": "A 股有整手、涨跌停、T+1 等硬约束；不模拟这些约束，回测会「买得进卖不出」。",
        "data": "目标权重、当日开盘价、前收盘价（算涨跌停价）、复权因子、账户现金。",
        "formula": "目标股数 = floor(目标金额 ÷ 开盘真实价 ÷ 100) × 100；"
                   "涨停价 = round(前收盘 × (1+涨跌幅比例), 2)。",
        "mistake": "常见错误：忽略涨停无法买入。动量策略常追到涨停股，若假设仍能买入，"
                   "收益会被显著高估。",
    },
    "成交撮合": {
        "what": "在 T+1 开盘价成交，买入价上浮滑点、卖出价下浮滑点，并扣佣金、过户费、印花税。",
        "why": "真实交易有冲击成本与税费；只有把这些算进去，收益才是能拿到的收益。",
        "data": "开盘真实价、复权因子、费率与滑点设置。",
        "formula": "买入成交价 = 开盘价 × (1+滑点)；卖出成交价 = 开盘价 × (1−滑点)；"
                   "佣金 = max(成交额 × 万三, 5 元)；印花税 = 成交额 × 万五（仅卖出）；"
                   "过户费 = 成交额 × 十万分之一。",
        "mistake": "常见错误：只算佣金不算印花税与滑点。高换手策略的实际拖累常在 2-3 个百分点/年，"
                   "忽略后回测会明显偏乐观。",
    },
    "持仓变化": {
        "what": "每天收盘记录每只持仓的股数、现价、市值、成本与浮动盈亏。",
        "why": "持仓是净值的来源，也是复盘「为什么亏/赚」的唯一入口。",
        "data": "每日收盘后复权价、复权因子、持仓后复权股数。",
        "formula": "市值 = 后复权股数 × 后复权收盘价；真实股数 = 后复权股数 × 复权因子。",
        "mistake": "常见错误：用「真实股数 × 后复权价」记账。送转后价格腰斩，会凭空生成 50% 假亏损。",
    },
    "资金与净值": {
        "what": "每日收盘把现金与持仓市值相加得到总资产，再除以初始资金得到净值。",
        "why": "净值是绩效评价的唯一输入；只有逐日重估，回撤与波动率才准确。",
        "data": "现金余额、持仓市值、初始资金。",
        "formula": "总资产(t) = 现金(t) + Σ 持仓市值；净值(t) = 总资产(t) ÷ 初始资金；"
                   "回撤(t) = 净值(t) ÷ max(净值(0..t)) − 1。",
        "mistake": "常见错误：只在调仓日重估。这样会漏掉期间的深度回撤，最大回撤被低估。",
    },
    "绩效评价": {
        "what": "用净值序列与交易流水计算累计收益、年化收益、最大回撤、夏普、胜率、换手率与成本。",
        "why": "单看年化收益会误导；年化、回撤、夏普、换手要一起看，才能判断策略是否可执行。",
        "data": "每日净值序列、逐笔成交、交易费用。",
        "formula": "年化 = 期末净值^(244 ÷ 交易日数) − 1；夏普 = (年化 − 无风险利率) ÷ 年化波动率；"
                   "卡玛 = 年化 ÷ |最大回撤|。",
        "mistake": "常见错误：样本内调参后直接看收益。参数越多越容易拟合噪声，"
                   "应保留样本外区间并做参数敏感性测试。",
    },
}


def _pick_rebalance(t: dict) -> dict | None:
    sels = t.get("selections", [])
    if not sels:
        return None
    labels = [s["date"] for s in sels]
    i = st.selectbox("选择一个调仓日作为教学案例", range(len(sels)),
                     format_func=lambda k: labels[k], index=len(sels) - 1, key="learn_sel")
    return sels[i]


def _pick_stock(s: dict) -> dict | None:
    cands = s.get("candidates", [])
    if not cands:
        return None
    labels = [f"{c['code']} {c['name']}｜得分 {c['score']}" for c in cands]
    i = st.selectbox("从候选池选一只股票", range(len(cands)), format_func=lambda k: labels[k],
                     key="learn_stock")
    return cands[i]


def _actual(step: str, t: dict, s: dict | None, stock: dict | None) -> None:
    st.markdown("##### 本次案例的实际计算结果")
    if step == "数据读取":
        meta = t.get("meta", {})
        daily = t.get("daily")
        st.markdown(
            f"- 装配矩阵：**{meta.get('universe_size', 0):,}** 只标的 × **{len(daily) if daily is not None else 0}** 个交易日\n"
            f"- 数据区间：{meta.get('data_start')} ~ {meta.get('data_end')}\n"
            f"- 预热起点：{meta.get('warmup_start')}（回测起点前 400 天）\n"
            f"- 数据版本：`{meta.get('data_version')}`，引擎版本 `{meta.get('engine_version')}`")
    elif step == "股票池筛选" and s:
        f = pd.DataFrame(s["funnel"]).rename(columns={"step": "过滤步骤", "remain": "剩余", "removed": "剔除"})
        df_show(f)
    elif step == "因子计算" and stock:
        st.markdown(f"以 **{stock['code']} {stock['name']}** 在 {s['date']} 为例：得分 `{stock['score']}`")
        extra = {k: v for k, v in stock.items()
                 if k not in ("rank", "code", "name", "score", "chosen", "weight")}
        if extra:
            st.json(extra)
        st.markdown("代入公式（以动量为例）：`得分 = 最新后复权价 ÷ 起点后复权价 − 1`，"
                    "上面 JSON 里的两个价格就是代入值，减一即为得分。")
    elif step == "选股信号" and s:
        n = len(s.get("chosen", []))
        st.markdown(f"- 该日入选 **{n}** 只，等权权重 = min(1/{n}, {s.get('max_weight'):.0%}) "
                    f"= **{min(1/max(n,1), s.get('max_weight', 0)):.2%}**\n"
                    f"- 信号生成时间：{s.get('generated_at')}　执行日：{s.get('exec_date')}\n"
                    f"- 最低入选得分（阈值）：{s.get('cutoff_score')}")
        if stock:
            st.markdown(f"- 该股排名 **第 {stock['rank']} 名**，"
                        f"{'入选' if stock['chosen'] else '未入选'}，目标权重 {stock['weight']:.2%}")
    elif step in ("交易订单", "成交撮合") and s:
        o = t.get("orders")
        f = t.get("fills")
        if stock is not None:
            code = stock["code"]
            if o is not None and len(o):
                oo = o[(o["code"] == code) & (o["date"] == s.get("exec_date"))]
                if len(oo):
                    r = oo.iloc[0]
                    st.markdown(f"- 委托：目标 **{int(r['want_shares'])}** 股，状态「{r['status']}」，"
                                f"原因：{r['reason']}")
                    st.markdown(f"- 当日开盘真实价：{r['open_price']} 元；整手取整后与目标市值的差额来自 100 股取整。")
            if f is not None and len(f):
                ff = f[(f["code"] == code) & (f["date"] == s.get("exec_date"))]
                if len(ff):
                    r = ff.iloc[0]
                    st.markdown(
                        f"- 成交：{int(r['shares'])} 股 @ {r['price']} 元 = {r['amount']:,.2f} 元\n"
                        f"- 费用拆分：佣金 {r['commission']:.2f} + 过户费 {r['transfer']:.2f} + "
                        f"印花税 {r['stamp']:.2f} = **{r['fee_total']:.2f}** 元\n"
                        f"- 滑点成本：**{r['slippage_cost']:.2f}** 元（成交价与开盘价之差 × 股数）")
    elif step == "持仓变化":
        pos = t.get("positions")
        if pos is not None and len(pos):
            d = pos["date"].max()
            st.markdown(f"- 以最后交易日 {d} 为例，持仓 {pos[pos['date'] == d].shape[0]} 只，"
                        f"合计市值 {pos[pos['date'] == d]['value'].sum():,.0f} 元")
            if stock is not None:
                p = pos[(pos["date"] == d) & (pos["code"] == stock["code"])]
                if len(p):
                    r = p.iloc[0]
                    st.markdown(f"- {stock['code']}：{int(r['shares'])} 股 × {r['price']} 元 = "
                                f"{r['value']:,.2f} 元，权重 {r['weight']:.2%}")
    elif step == "资金与净值":
        daily = t.get("daily")
        if daily is not None and len(daily):
            r = daily.iloc[-1]
            prev = daily.iloc[-2]
            st.markdown(
                f"- 最后交易日 {r['date']}：现金 {r['cash']:,.2f} + 持仓市值 {r['market_value']:,.2f} "
                f"= 总资产 {r['equity']:,.2f}\n"
                f"- 净值 = {r['equity']:,.2f} ÷ {t['request'].get('cash'):,.0f} = **{r['nav']:.4f}**\n"
                f"- 当日收益 = {r['nav']:.4f} ÷ {prev['nav']:.4f} − 1 = **{(r['nav']/prev['nav']-1):.4%}**\n"
                f"- 当日回撤 = {r['nav']:.4f} ÷ 历史最高 − 1 = **{r['drawdown']:.4%}**")
    elif step == "绩效评价":
        m = t.get("metrics") or {}
        st.markdown(
            f"- 累计收益 {fmt_pct(m.get('累计收益率'))}；年化 {fmt_pct(m.get('年化收益率'))}；"
            f"最大回撤 {fmt_pct(m.get('最大回撤'))}\n"
            f"- 夏普 {m.get('夏普比率', 0):.2f}；卡玛 {m.get('卡玛比率', 0):.2f}；"
            f"胜率 {fmt_pct(m.get('胜率'))}；换手 {m.get('年化换手率', 0):.2f} 倍/年\n"
            f"- 总费用 {m.get('总费用', 0):,.2f} 元，交易 {m.get('交易笔数', 0)} 笔")
    else:
        st.caption("先在上方选择调仓日与股票，再查看本步的实际计算。")


def _case_study(t: dict) -> None:
    st.markdown("### 完整案例：一笔交易从数据到卖出")
    fills = t.get("fills")
    if fills is None or len(fills) == 0:
        st.info("该次回测没有成交记录，无法生成案例。")
        return
    f = fills.copy()
    buys = f[f["side"] == "buy"]
    if buys.empty:
        st.info("该次回测没有买入成交。")
        return
    labels = (buys["date"] + " " + buys["code"] + " " + buys["name"].fillna("") + " " +
              buys["shares"].astype(str) + " 股 @ " + buys["price"].astype(str))
    i = st.selectbox("选择一笔买入作为案例起点", range(len(buys)),
                     format_func=lambda k: labels.iloc[k], index=len(buys) // 2, key="learn_case")
    buy = buys.iloc[i]
    code = str(buy["code"])
    later = f[(f["code"] == code) & (f["side"] == "sell") & (f["date"] > buy["date"])]
    sell = later.iloc[0] if len(later) else None
    st.caption(f"案例标的 {code} {buy['name']}，买入日 {buy['date']}"
               + (f"，卖出日 {sell['date']}" if sell is not None else "（截至回测结束仍未卖出）"))

    raw = da.sample_rows(code, str(buy["date"]))
    r = raw.get("raw") or {}
    c = raw.get("clean") or {}

    with st.expander("第 1 步 · 读取原始行情（数据库里真实存在的记录）", expanded=True):
        st.json({
            "数据来源": f"data/raw/em/kline/{code}.parquet",
            "日期": str(buy["date"]), "原始开盘价": r.get("open_raw"),
            "原始收盘价": r.get("close_raw"), "成交量(手)": r.get("volume"),
            "成交额(元)": r.get("amount"),
            "后复权收盘价": c.get("close"), "复权因子": c.get("adj_factor"),
        })
        st.caption("真实价 = 后复权价 ÷ 复权因子，本例两者相除应回到原始收盘价。")

    sig = t.get("signals")
    sig_row = None
    if sig is not None and len(sig):
        cand = sig[(sig["code"] == code) & (sig["exec_date"] == buy["date"])]
        if len(cand):
            sig_row = cand.iloc[0]
    with st.expander("第 2 步 · 生成信号（T 日收盘）"):
        if sig_row is not None:
            st.json({"信号日": sig_row["date"], "生成时间": sig_row["generated_at"],
                     "动作": sig_row["action"], "目标权重": sig_row["target_weight"],
                     "信号日后复权收盘": sig_row["close_hfq"], "信号日真实收盘": sig_row["close_real"]})
        else:
            st.caption("该笔买入由「维持/加仓」产生，可在回测实验室第 4 步查看当日全部信号。")
        st.caption("信号只决定「想买多少」，不决定成交价；成交发生在下一个交易日的开盘。")

    o = t.get("orders")
    order_row = None
    if o is not None and len(o):
        cand = o[(o["code"] == code) & (o["date"] == buy["date"]) & (o["side"] == "buy")]
        if len(cand):
            order_row = cand.iloc[0]
    with st.expander("第 3 步 · 委托（目标股数与可成交性检查）"):
        if order_row is not None:
            st.json({"执行日": order_row["date"], "目标股数": int(order_row["want_shares"]),
                     "开盘真实价": order_row["open_price"], "状态": order_row["status"],
                     "原因": order_row["reason"]})
        st.caption("检查项：是否涨停（买不进）、是否停牌（顺延）、资金是否够、是否满足 100 股整手。")

    with st.expander("第 4 步 · 成交（价格、股数与费用）", expanded=True):
        st.json({"成交价": buy["price"], "股数": int(buy["shares"]), "金额": buy["amount"],
                 "佣金": buy["commission"], "过户费": buy["transfer"],
                 "印花税": buy["stamp"], "费用合计": buy["fee_total"],
                 "滑点成本": buy["slippage_cost"]})
        st.markdown(f"买入金额 = {int(buy['shares'])} × {buy['price']} = **{buy['amount']:,.2f}** 元；"
                    f"佣金 = max({buy['amount']:,.2f} × 万三, 5) = **{buy['commission']:,.2f}** 元。")

    hold_date = None
    pos = t.get("positions")
    if pos is not None and len(pos):
        p = pos[(pos["code"] == code) & (pos["date"] >= buy["date"])]
        if len(p):
            hold_row = p.iloc[min(20, len(p) - 1)]
            hold_date = hold_row["date"]
            with st.expander("第 5 步 · 持有（每天收盘重估）", expanded=True):
                st.json({"日期": hold_row["date"], "股数": int(hold_row["shares"]),
                         "现价": hold_row["price"], "市值": hold_row["value"],
                         "成本": hold_row["cost"], "浮动盈亏": hold_row["pnl_pct"],
                         "占组合权重": hold_row["weight"]})
                st.markdown(f"市值 = {int(hold_row['shares'])} × {hold_row['price']} = "
                            f"**{hold_row['value']:,.2f}** 元；浮动盈亏 = "
                            f"{hold_row['price']} ÷ {hold_row['cost']} − 1 = "
                            f"**{hold_row['pnl_pct']:.2%}**。")

    with st.expander("第 6 步 · 卖出与这笔交易的盈亏", expanded=True):
        if sell is not None:
            gross = float(sell["amount"]) - float(buy["amount"])
            net = gross - float(buy["fee_total"]) - float(sell["fee_total"])
            st.json({"卖出日": sell["date"], "卖出价": sell["price"], "股数": int(sell["shares"]),
                     "卖出金额": sell["amount"], "卖出费用": sell["fee_total"],
                     "滑点成本": sell["slippage_cost"]})
            st.markdown(
                f"- 价差收益 = {sell['amount']:,.2f} − {buy['amount']:,.2f} = **{gross:,.2f}** 元\n"
                f"- 扣双边费用 = {gross:,.2f} − {buy['fee_total']:,.2f} − {sell['fee_total']:,.2f} "
                f"= **{net:,.2f}** 元\n"
                f"- 这笔交易对净值的贡献 = {net:,.2f} ÷ {t['request'].get('cash'):,.0f} ≈ "
                f"**{net / float(t['request'].get('cash', 1_000_000)):.4%}**")
        else:
            st.caption("截至回测结束该股仍未卖出，属于持仓浮盈/浮亏。")
        st.caption("注意：若持有期间发生送转，股数与价格会同向变化，但市值连续 —— 这正是后复权股数记账的作用。")


def render() -> None:
    page_header("学习模式", "跟着本次真实回测，逐步理解每一步在做什么、公式怎么算、容易错在哪里。")
    run_id = pick_run("learn_run_pick", "选择用于教学的实盘回测记录")
    if not run_id:
        return
    t = load_run(run_id)

    tab_step, tab_case, tab_errors = st.tabs(["按步骤学习", "完整案例", "常见错误与影响"])
    with tab_step:
        step = st.radio("步骤", STEPS, horizontal=True, key="learn_step")
        know = KNOW[step]
        c1, c2 = st.columns([1.15, 1])
        with c1:
            st.markdown(f"#### {step}")
            st.markdown(f"**这一步在做什么**\n\n{know['what']}")
            st.markdown(f"**为什么需要**\n\n{know['why']}")
            st.markdown(f"**用到哪些数据**\n\n{know['data']}")
            st.markdown(f"**计算逻辑与公式**\n\n{know['formula']}")
        with c2:
            s = _pick_rebalance(t) if step not in ("数据读取", "绩效评价") else None
            stock = _pick_stock(s) if s and step in ("因子计算", "选股信号", "交易订单", "成交撮合", "持仓变化") else None
            _actual(step, t, s, stock)
        st.info(f"**常见错误**：{know['mistake']}")
    with tab_case:
        _case_study(t)
    with tab_errors:
        st.markdown("#### 六类最容易犯的错，以及它们如何污染回测结果")
        rows = [
            {"错误": "未来函数（用当日收盘价成交）", "后果": "收益虚高，实盘不可复现",
             "平台如何规避": "T 日收盘出信号，T+1 开盘成交，信号与成交严格分离"},
            {"错误": "忽略涨跌停", "后果": "买得进涨停板、卖不掉跌停板，收益虚高",
             "平台如何规避": "按前收盘 × 板块比例算涨跌停价，触及即不成交"},
            {"错误": "忽略停牌", "后果": "高估流动性，回撤被低估",
             "平台如何规避": "当日无行情视为停牌，委托顺延到复牌日"},
            {"错误": "忽略费用与滑点", "后果": "高换手策略年化虚高 2-3 个百分点",
             "平台如何规避": "佣金（最低 5 元）+ 过户费 + 印花税 + 滑点全部计入逐笔成交"},
            {"错误": "幸存者偏差", "后果": "只统计活到今天的股票，小市值策略虚高 10 个百分点以上",
             "平台如何规避": "dim_stock 保留退市股票与退市日，按存续期还原股票池"},
            {"错误": "前复权增量拼接", "后果": "历史价格被新分红改写，收益率悄然失真",
             "平台如何规避": "数据仓统一存后复权价，前复权仅在展示层换算"},
        ]
        df_show(pd.DataFrame(rows))
        st.caption("如果某一步的结果与你预期不符，可以回到「回测实验室」逐步核对每一步的中间数据，"
                   "这正是留痕目录存在的意义。")
