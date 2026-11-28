"""回测实验室：把一次回测拆成 9 个步骤，每步都能看到真实中间结果。

数据只来自 output/runs/<run_id>/（选股明细、信号、订单、成交、每日账户、每日持仓），
不重新计算、不构造示例数据，保证「看到的就是当时算的」。
"""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import streamlit as st

import config
from engine import data_audit as da
from engine.backtest import BacktestRequest, run
from engine.strategies import PARAM_SCHEMA, STRATEGIES
from web.views.common import df_show, fmt_pct, kpi_row, load_run, nav_fig, page_header, pick_run

STEPS = [
    "1 数据准备",
    "2 股票池筛选",
    "3 因子计算",
    "4 选股信号",
    "5 交易订单",
    "6 成交撮合",
    "7 持仓变化",
    "8 资金与净值",
    "9 绩效评价",
]

STEP_DESC = {
    STEPS[0]: "装配回测矩阵：把数据仓里的后复权价、复权因子、交易状态读成「日期 × 证券」的数组，"
              "并多取 400 天作为预热期，避免动量/均线在起点处失真。",
    STEPS[1]: "按交易日过滤可交易标的：当日有行情、已上市、上市满 N 日、成交额达标、价格达标、剔除 ST。",
    STEPS[2]: "在通过过滤的标的上计算因子得分（动量/波动率/趋势等），并按得分排序。",
    STEPS[3]: "取得分最高的 N 只作为目标组合，等权配置且单票不超过上限；T 日收盘生成，T+1 开盘执行。",
    STEPS[4]: "把目标权重换算成委托：先卖后买，整手 100 股，记录每笔委托的成交状态与未成交原因。",
    STEPS[5]: "在 T+1 开盘价上撮合：涨停不买、跌停不卖、停牌顺延、T+1 锁定；按真实价成交并计费用与滑点。",
    STEPS[6]: "记录每个交易日收盘时的持仓明细：股数、现价、市值、成本与浮动盈亏。",
    STEPS[7]: "每日收盘按市值重估：现金 + 持仓市值 = 总资产，再折算净值、当日收益与回撤。",
    STEPS[8]: "用净值序列与交易流水计算收益、回撤、夏普、胜率、换手率与成本构成。",
}


# ---------------------------------------------------------------- 新建回测
def _run_form() -> None:
    with st.expander("新建一次带留痕的回测", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        names = list(STRATEGIES.keys())
        strat = c1.selectbox("策略", names, index=names.index("低波动") if "低波动" in names else 0,
                             key="lab_strat")
        pool = c2.selectbox("股票池", ["全市场", "沪深300", "中证500", "自定义"], key="lab_pool")
        rebalance = c3.selectbox("调仓频率", ["每月", "每周", "每季"], key="lab_reb")
        hold = c4.number_input("持仓数量", 1, 100, 20, 1, key="lab_hold")

        c1, c2, c3, c4 = st.columns(4)
        start = c1.date_input("开始日期", value=date(2016, 1, 4), key="lab_start")
        end = c2.date_input("结束日期", value=date(2026, 11, 27), key="lab_end")
        cash = c3.number_input("初始资金(元)", 10000.0, 1e9, 1_000_000.0, 100000.0, key="lab_cash")
        max_w = c4.slider("单票上限(%)", 1, 100, 10, 1, key="lab_maxw")

        params = {}
        for spec in PARAM_SCHEMA.get(strat, []):
            params[spec["key"]] = st.slider(f"{spec['label']}（{strat}）", int(spec["min"]),
                                            int(spec["max"]), int(spec["default"]),
                                            step=int(spec.get("step", 1)), key=f"lab_{spec['key']}")
        if st.button("运行并留痕", type="primary", key="lab_run"):
            req = BacktestRequest(start=str(start), end=str(end), strategy=strat, params=params,
                                  rebalance=rebalance, hold_num=int(hold),
                                  max_weight=max_w / 100.0, cash=float(cash), pool=pool)
            bar = st.progress(0.0, text="运行中 ...")
            with st.spinner("引擎运行中（含全链路留痕）..."):
                res = run(req, progress=lambda p, m: bar.progress(min(p, 1.0)))
            bar.empty()
            st.session_state["last_run_id"] = res.run_id
            st.success(f"完成：{res.run_id}（收益 {fmt_pct(res.metrics.get('累计收益率'))}，"
                       f"耗时 {res.elapsed:.1f} 秒）")
            st.rerun()


# ---------------------------------------------------------------- 步骤渲染
def _step1(t: dict) -> None:
    meta, req = t.get("meta", {}), t.get("request", {})
    kpi_row([
        ("标的数量", f"{meta.get('universe_size', 0):,}", ""),
        ("数据区间", f"{meta.get('data_start')} ~ {meta.get('data_end')}", ""),
        ("预热起点", str(meta.get("warmup_start", "-")), ""),
        ("数据版本", str(meta.get("data_version", "-")), ""),
    ])
    st.caption("数据准备不读 CSV、不读临时文件，统一由 engine/data_loader.build_matrix 从数据仓装配矩阵。")
    st.json({
        "策略": req.get("strategy"), "参数": req.get("params"),
        "回测区间": f"{req.get('start')} ~ {req.get('end')}",
        "调仓频率": req.get("rebalance"), "持仓数量": req.get("hold_num"),
        "单票上限": req.get("max_weight"), "股票池": req.get("pool"),
        "初始资金": req.get("cash"), "佣金率": req.get("commission"),
        "印花税": req.get("stamp"), "滑点": req.get("slippage"),
        "最小日均成交额": req.get("min_amt"), "剔除ST": req.get("exclude_st"),
        "引擎版本": meta.get("engine_version"), "留痕目录": str(t.get("dir")),
    })
    daily = t.get("daily")
    if daily is not None and len(daily):
        st.caption(f"本次回测实际推进 {len(daily):,} 个交易日，首日 {daily['date'].iloc[0]}，"
                   f"末日 {daily['date'].iloc[-1]}。")


def _selection_picker(t: dict) -> dict | None:
    sels = t.get("selections", [])
    if not sels:
        st.info("本次回测没有产生调仓记录。")
        return None
    labels = [f"{s['date']} → 执行 {s.get('exec_date', '-')}（入选 {len(s.get('chosen', []))} 只）"
              for s in sels]
    i = st.selectbox("选择调仓日", range(len(sels)), format_func=lambda k: labels[k],
                     index=len(sels) - 1, key="lab_sel_date")
    return sels[i]


def _step2(t: dict) -> None:
    s = _selection_picker(t)
    if not s:
        return
    st.caption(f"{s['date']} 收盘时点：{s['note']}")
    funnel = pd.DataFrame(s["funnel"]).rename(
        columns={"step": "过滤步骤", "remain": "剩余标的", "removed": "本步剔除"})
    df_show(funnel)
    st.caption("每个「本步剔除」都可以理解成一条硬约束：任一条件不满足，该股票当天就不会进入候选池。")


def _step3(t: dict) -> None:
    s = _selection_picker(t)
    if not s:
        return
    cands = pd.DataFrame(s.get("candidates", []))
    if cands.empty:
        st.info("该调仓日没有可打分的标的。")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("过滤后可选标的", f"{s['eligible']:,}")
    c2.metric("有因子值的标的", f"{s['scored']:,}")
    c3.metric("入选阈值（最低分）", f"{s['cutoff_score']}")
    st.caption("下表是该日按得分排序的前 30 只，「入选」列标记是否进入目标组合；"
               "得分列即策略因子值，右侧是因子计算用到的原始价格。")
    show = cands.rename(columns={"rank": "排名", "code": "代码", "name": "名称", "score": "因子得分",
                                 "chosen": "入选", "weight": "目标权重"})
    df_show(show, height=420)
    if len(cands) > 3:
        st.caption("得分分布（前 30 名）")
        st.bar_chart(cands.set_index("code")["score"])


def _step4(t: dict) -> None:
    s = _selection_picker(t)
    if not s:
        return
    sig = t.get("signals")
    st.caption(f"信号生成时间：{s.get('generated_at')}　信号日：{s['date']}　执行日：{s.get('exec_date')}")
    chosen = pd.DataFrame(s.get("chosen", []))
    if len(chosen):
        chosen = chosen.rename(columns={"code": "代码", "name": "名称", "score": "因子得分",
                                        "weight": "目标权重", "rank": "排名"})
        df_show(chosen)
    else:
        st.info("该日无入选标的（全部空仓或过滤后为空）。")
    if sig is not None and len(sig):
        day = sig[sig["date"] == s["date"]].copy()
        if len(day):
            day = day.rename(columns={"date": "信号日", "exec_date": "执行日", "generated_at": "生成时间",
                                      "code": "代码", "name": "名称", "action": "动作",
                                      "target_weight": "目标权重", "close_hfq": "信号日后复权收盘",
                                      "close_real": "信号日真实收盘"})
            df_show(day, height=320, caption="该调仓日的全部信号（含退出信号）")


def _orders_for(t: dict, s: dict) -> pd.DataFrame:
    orders = t.get("orders")
    if orders is None or len(orders) == 0:
        return pd.DataFrame()
    return orders[orders["date"] == s.get("exec_date")]


def _step5(t: dict) -> None:
    s = _selection_picker(t)
    if not s:
        return
    o = _orders_for(t, s)
    if o.empty:
        st.info(f"执行日 {s.get('exec_date')} 没有委托记录。")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("委托笔数", f"{len(o):,}")
    c2.metric("已成交", f"{int((o['status'] == '已成交').sum()):,}")
    c3.metric("未成交", f"{int((o['status'] != '已成交').sum()):,}")
    show = o.copy()
    show["side"] = show["side"].map({"buy": "买入", "sell": "卖出"})
    df_show(show.rename(columns={"date": "执行日", "code": "代码", "name": "名称", "side": "方向",
                                 "want_shares": "目标股数", "status": "状态", "reason": "原因",
                                 "open_price": "开盘真实价"}), height=360)
    st.caption("未成交原因包括：停牌顺延、涨停无法买入、跌停无法卖出、T+1 锁定、整手不足、资金不足。")


def _step6(t: dict) -> None:
    s = _selection_picker(t)
    if not s:
        return
    f = t.get("fills")
    day = f[f["date"] == s.get("exec_date")] if f is not None and len(f) else pd.DataFrame()
    if day.empty:
        st.info(f"执行日 {s.get('exec_date')} 没有成交记录。")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("成交笔数", f"{len(day):,}")
    c2.metric("成交金额", f"{day['amount'].sum()/1e4:,.0f} 万元")
    c3.metric("手续费合计", f"{day['fee_total'].sum():,.2f} 元")
    c4.metric("滑点成本", f"{day['slippage_cost'].sum():,.2f} 元")
    show = day.copy()
    show["side"] = show["side"].map({"buy": "买入", "sell": "卖出"})
    df_show(show.rename(columns={"date": "执行日", "code": "代码", "name": "名称", "side": "方向",
                                 "price": "成交价", "shares": "成交股数", "amount": "成交金额",
                                 "commission": "佣金", "transfer": "过户费", "stamp": "印花税",
                                 "fee_total": "费用合计", "slippage_cost": "滑点成本",
                                 "reason": "撮合说明"}), height=300)

    st.markdown("##### 单笔成交追溯")
    labels = (show["code"] + " " + show["name"].fillna("") + " " + show["side"] + " " +
              show["shares"].astype(str) + " 股 @ " + show["price"].astype(str))
    pick = st.selectbox("选择一笔成交，向下追溯它的委托、信号、选股与原始行情",
                        range(len(day)), format_func=lambda k: labels.iloc[k], key="lab_fill_pick")
    fill = day.iloc[pick]
    code = str(fill["code"])
    chain = [
        {"层级": "① 成交", "内容": f"{fill['date']} {fill['side']} {code} "
                                  f"{int(fill['shares'])} 股 @ {fill['price']} 元，"
                                  f"费用 {fill['fee_total']:.2f} 元"},
        {"层级": "② 委托", "内容": _order_text(t, s, code, fill["side"])},
        {"层级": "③ 信号", "内容": _signal_text(t, s, code)},
        {"层级": "④ 选股", "内容": _select_text(s, code)},
    ]
    df_show(pd.DataFrame(chain))
    raw = da.sample_rows(code, str(fill["date"]))
    if raw.get("raw"):
        r, c = raw["raw"], raw.get("clean") or {}
        st.caption("⑤ 原始行情（数据库记录）")
        st.json({
            "日期": str(fill["date"]), "原始开盘": r.get("open_raw"), "原始收盘": r.get("close_raw"),
            "成交量(手)": r.get("volume"), "成交额(元)": r.get("amount"),
            "后复权收盘": c.get("close"), "复权因子": c.get("adj_factor"),
            "成交价还原校验": round(float(c.get("close", 0)) / float(c.get("adj_factor", 1) or 1), 3)
            if c else None,
        })


def _order_text(t: dict, s: dict, code: str, side: str) -> str:
    o = _orders_for(t, s)
    if o is None or o.empty:
        return "无委托记录"
    hit = o[(o["code"] == code) & (o["side"] == side)]
    if hit.empty:
        return "无对应委托记录"
    r = hit.iloc[0]
    return (f"{r['date']} {r['side']} {code} 目标 {int(r['want_shares'])} 股，"
            f"状态「{r['status']}」，原因：{r['reason']}；当日开盘真实价 {r['open_price']}")


def _signal_text(t: dict, s: dict, code: str) -> str:
    sig = t.get("signals")
    if sig is None or sig.empty:
        return "无信号记录"
    hit = sig[(sig["code"] == code) & (sig["date"] == s["date"])]
    if hit.empty:
        return "无对应信号记录"
    r = hit.iloc[0]
    return (f"{r['generated_at']} 生成：{r['action']}，目标权重 {r['target_weight']}，"
            f"信号日后复权收盘 {r['close_hfq']}（真实价 {r['close_real']}），执行日 {r['exec_date']}")


def _select_text(s: dict, code: str) -> str:
    for r in s.get("candidates", []):
        if r["code"] == code:
            extra = {k: v for k, v in r.items()
                     if k not in ("rank", "code", "name", "score", "chosen", "weight")}
            return (f"{s['date']} 排名第 {r['rank']}，因子得分 {r['score']}，"
                    f"{'入选' if r['chosen'] else '未入选'}，目标权重 {r['weight']}；明细 {extra}")
    return "未进入该日前 30 名候选"


def _step7(t: dict) -> None:
    pos = t.get("positions")
    if pos is None or pos.empty:
        st.info("没有持仓记录。")
        return
    dates = sorted(pos["date"].unique())
    d = st.selectbox("选择交易日", dates, index=len(dates) - 1, key="lab_pos_date")
    day = pos[pos["date"] == d].copy()
    c1, c2, c3 = st.columns(3)
    c1.metric("持仓只数", f"{len(day):,}")
    c2.metric("持仓市值", f"{day['value'].sum():,.0f} 元")
    c3.metric("平均浮动盈亏", f"{(day['pnl_pct'].mean()*100):.2f}%")
    show = day.drop(columns=["date"]).rename(columns={
        "code": "代码", "name": "名称", "shares": "股数", "price": "现价(真实)",
        "value": "市值", "cost": "成本(真实)", "pnl_pct": "浮动盈亏", "weight": "权重"})
    if "浮动盈亏" in show:
        show["浮动盈亏"] = (show["浮动盈亏"] * 100).round(2).astype(str) + "%"
    if "权重" in show:
        show["权重"] = (show["权重"] * 100).round(2).astype(str) + "%"
    df_show(show, height=340)
    st.caption("持仓股数为真实股数（后复权股数 × 复权因子），因此送转后股数会自动变为市场真实股数。")
    daily = t.get("daily")
    if daily is not None and len(daily):
        sub = daily[["date", "positions", "market_value"]].rename(
            columns={"date": "日期", "positions": "持仓只数", "market_value": "持仓市值"})
        st.line_chart(sub.set_index("日期"))


def _step8(t: dict) -> None:
    daily = t.get("daily")
    nav = t.get("nav")
    if daily is None or daily.empty:
        st.info("没有每日账户记录。")
        return
    if nav is not None and len(nav):
        st.plotly_chart(nav_fig(nav, height=460), width="stretch")
    show = daily.copy()
    for col, digits in (("nav", 4), ("daily_return", 4), ("drawdown", 4)):
        if col in show:
            show[col] = show[col].astype(float).round(digits)
    show = show.rename(columns={"date": "日期", "cash": "现金", "market_value": "持仓市值",
                                "equity": "总资产", "nav": "净值", "daily_return": "当日收益率",
                                "drawdown": "回撤", "positions": "持仓只数",
                                "buy_amount": "买入金额", "sell_amount": "卖出金额", "fee": "当日费用"})
    st.caption("逐日账户：现金 + 持仓市值 = 总资产；净值 = 总资产 ÷ 初始资金。")
    df_show(show, height=360)
    st.download_button("导出每日账户 CSV", show.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{t['run_id']}_daily.csv", mime="text/csv")


def _step9(t: dict) -> None:
    m = t.get("metrics") or t.get("meta", {}).get("metrics", {}) or {}
    kpi_row([
        ("累计收益率", fmt_pct(m.get("累计收益率")), ""),
        ("年化收益率", fmt_pct(m.get("年化收益率")), ""),
        ("最大回撤", fmt_pct(m.get("最大回撤")), ""),
        ("夏普比率", f"{m.get('夏普比率', 0):.2f}", ""),
        ("胜率", fmt_pct(m.get("胜率")), ""),
        ("年化换手率", f"{m.get('年化换手率', 0):.2f}", ""),
    ])
    c1, c2 = st.columns([1, 1])
    with c1:
        st.caption("绩效指标（来自 trace/metrics.json）")
        rows = [{"指标": k,
                 "取值": (f"{v:.6f}" if isinstance(v, float) else str(v))}
                for k, v in m.items() if not isinstance(v, dict)]
        df_show(pd.DataFrame(rows), height=360)
    with c2:
        st.caption("成本构成（来自逐笔成交留痕）")
        f = t.get("fills")
        if f is not None and len(f):
            cost = pd.DataFrame([
                {"成本项": "佣金", "金额": round(float(f["commission"].sum()), 2)},
                {"成本项": "过户费", "金额": round(float(f["transfer"].sum()), 2)},
                {"成本项": "印花税", "金额": round(float(f["stamp"].sum()), 2)},
                {"成本项": "滑点成本", "金额": round(float(f["slippage_cost"].sum()), 2)},
            ])
            cost["占总成交额"] = (cost["金额"] / float(f["amount"].sum()) * 100).round(4).astype(str) + "%"
            df_show(cost, height=220)
            st.caption(f"成交 {len(f):,} 笔，累计成交额 {f['amount'].sum()/1e4:,.0f} 万元。")
        else:
            st.info("没有成交记录。")
    req = t.get("request", {})
    st.caption(f"回测记录：{t['run_id']}　策略 {req.get('strategy')}　"
               f"{req.get('start')} ~ {req.get('end')}　数据版本 {t.get('data_version', '-')}")
    st.download_button("导出该次回测的 trace.json",
                       (t["dir"] / "trace.json").read_bytes(),
                       file_name=f"{t['run_id']}_trace.json", mime="application/json")


def render() -> None:
    page_header("回测实验室", "把回测拆成 9 个步骤：每一步都能点开看真实中间结果，"
                          "并从最终收益一路追溯到某笔成交对应的原始行情。")
    _run_form()

    run_id = pick_run("lab_run_pick", "选择回测记录")
    if not run_id:
        return
    t = load_run(run_id)
    req = t.get("request", {})
    st.caption(f"记录 {run_id}｜策略 {req.get('strategy')}｜持仓 {req.get('hold_num')}｜"
               f"{req.get('start')} ~ {req.get('end')}｜{req.get('rebalance')}｜"
               f"留痕目录 `{t['dir']}`")

    step = st.radio("回测流程", STEPS, horizontal=True, label_visibility="collapsed")
    st.markdown(f"**{step}**")
    st.caption(STEP_DESC[step])

    if step == STEPS[0]:
        _step1(t)
    elif step == STEPS[1]:
        _step2(t)
    elif step == STEPS[2]:
        _step3(t)
    elif step == STEPS[3]:
        _step4(t)
    elif step == STEPS[4]:
        _step5(t)
    elif step == STEPS[5]:
        _step6(t)
    elif step == STEPS[6]:
        _step7(t)
    elif step == STEPS[7]:
        _step8(t)
    else:
        _step9(t)
