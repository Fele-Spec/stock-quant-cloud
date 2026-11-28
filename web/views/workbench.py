"""回测工作台：参数配置 + 结果查看（原首页功能，保持行为不变）。"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import config
from engine import data_loader as dl
from engine.backtest import BacktestRequest, run
from engine.strategies import PARAM_SCHEMA, STRATEGIES
from web.views.common import df_show, fmt_pct, kpi_card, kpi_row, page_header


@st.cache_data(show_spinner=False)
def _stats() -> dict:
    return dl.warehouse_stats()


def render() -> None:
    page_header("回测工作台", "配置策略与交易规则，运行回测并查看结果；每次回测的完整过程会自动留痕，"
                          "可在「回测实验室」逐步复查。")
    info = _stats()
    if info["rows"] == 0:
        st.error("数据仓为空。请先运行 etl/build_warehouse.py 完成首次建库。")
        st.stop()

    kpi_row([
        ("股票数", f"{info['stocks']:,}", ""),
        ("日线记录", f"{info['rows']:,}", ""),
        ("数据区间", f"{info['start']} ~ {info['end']}", ""),
        ("数据仓体积", f"{info['size_mb']:.0f} MB", ""),
    ])

    col_left, _, col_right = st.columns([1.05, 0.02, 3.2], gap="medium")

    with col_left:
        st.markdown("#### 策略配置")
        _names = list(STRATEGIES.keys())
        strat_name = st.selectbox("策略", _names,
                                  index=_names.index("低波动") if "低波动" in _names else 0)
        strat = STRATEGIES[strat_name]
        st.caption(strat.desc)
        if strat_name in ("动量轮动", "趋势跟踪"):
            st.caption("提示：A 股全市场动量历史上偏负，建议配合大市值股票池（如沪深300）。")

        params = {}
        for spec in PARAM_SCHEMA.get(strat_name, []):
            params[spec["key"]] = st.slider(spec["label"], int(spec["min"]), int(spec["max"]),
                                            int(spec["default"]), step=int(spec.get("step", 1)))

        pool = st.selectbox("股票池", ["全市场", "沪深300", "中证500", "自定义"])
        custom = ""
        if pool == "自定义":
            custom = st.text_area("代码列表（逗号分隔）", "600519,000858,300750,601318")

        today = date.today()
        d_default_start = datetime.strptime(config.DEFAULT_START, "%Y-%m-%d").date()
        d_default_end = datetime.strptime(info["end"], "%Y-%m-%d").date() if info["end"] else today
        date_range = st.date_input("回测区间", value=(d_default_start, d_default_end),
                                   min_value=date(2005, 1, 1), max_value=today)
        rebalance = st.selectbox("调仓频率", ["每月", "每周", "每季", "每日"], index=0)
        hold_num = st.number_input("持仓数量", min_value=1, max_value=100,
                                   value=config.DEFAULT_HOLD_NUM, step=1)
        max_weight = st.slider("单票仓位上限(%)", 1, 100, int(config.DEFAULT_MAX_WEIGHT * 100), 1)
        st.markdown("#### 交易设置")
        commission = st.number_input("佣金(万分之)", 0.0, 30.0, 3.0, 0.5) / 10000
        slippage = st.number_input("滑点(千分之)", 0.0, 20.0, 1.0, 0.5) / 1000
        exclude_st = st.checkbox("剔除 ST / *ST", value=True)
        min_amt = st.number_input("最小日均成交额(万元)", 0.0, 100000.0, 2000.0, 500.0) * 10000
        cash = st.number_input("初始资金(元)", 10000.0, 1e9, float(config.DEFAULT_CASH), 100000.0)

        run_btn = st.button("开始回测", type="primary", use_container_width=True)
        if st.button("清空对比结果", use_container_width=True):
            st.session_state["runs"] = []
            st.rerun()

    with col_right:
        if "runs" not in st.session_state:
            st.session_state["runs"] = []

        if run_btn:
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start, end = date_range
            else:
                start, end = d_default_start, d_default_end
            req = BacktestRequest(
                start=str(start), end=str(end), strategy=strat_name, params=params,
                rebalance=rebalance, hold_num=int(hold_num),
                max_weight=max_weight / 100.0, cash=float(cash),
                commission=commission, slippage=slippage, pool=pool, custom_codes=custom,
                exclude_st=exclude_st, min_amt=float(min_amt),
            )
            prog = st.progress(0.0, text="准备数据 ...")
            msg = st.empty()

            def _cb(p: float, m: str) -> None:
                prog.progress(min(p, 1.0), text=f"回测中 {p*100:.0f}%")
                msg.caption(m)

            with st.spinner("引擎运行中 ..."):
                try:
                    res = run(req, progress=_cb)
                except Exception as exc:  # noqa: BLE001
                    prog.empty()
                    st.exception(exc)
                    st.stop()
            prog.empty()
            msg.empty()
            label = (f"{strat_name} · 持仓{int(hold_num)} · {rebalance} · "
                     f"{str(start)[:10]}~{str(end)[:10]}")
            st.session_state["runs"].append({"label": label, "res": res})
            st.session_state["runs"] = st.session_state["runs"][-10:]
            st.session_state["last_run_id"] = res.run_id

            out_dir = config.OUTPUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir.mkdir(parents=True, exist_ok=True)
            xlsx = out_dir / "回测结果.xlsx"
            with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
                res.nav.to_excel(w, sheet_name="净值序列")
                (res.trades if len(res.trades) else pd.DataFrame(columns=["date"])).to_excel(
                    w, sheet_name="交易明细", index=False)
                pd.DataFrame([res.metrics]).T.rename(columns={0: "值"}).to_excel(w, sheet_name="绩效指标")
                pd.DataFrame(getattr(res, "final_holdings", [])).to_excel(
                    w, sheet_name="期末持仓", index=False)
            res.nav.to_parquet(out_dir / "nav.parquet")
            st.session_state["last_export"] = str(xlsx)

        runs = st.session_state["runs"]
        if not runs:
            st.info("左侧设置参数后点击「开始回测」。回测在本地运行，完整过程保存在 output/runs/ 目录。")
            st.markdown("#### 使用步骤")
            st.markdown(
                "1. 在左栏选择策略、股票池与回测区间，按需调整持仓数量、费率与滑点；\n"
                "2. 点击「开始回测」，进度条显示执行进度（全市场十年约 10 秒）；\n"
                "3. 右栏查看绩效指标卡、净值与回撤曲线、期末持仓与交易明细；\n"
                "4. 改参数后再运行，会自动保留上一条净值曲线用于横向对比（最多 10 组）；\n"
                "5. 想看每一步的中间结果，去「回测实验室」；想理解原理，去「学习模式」。"
            )
            st.markdown("#### 数据与口径状态")
            c1, c2 = st.columns(2)
            meta = sorted(config.META_DIR.glob("update_*.json"))
            update_txt = "云端不执行增量更新（数据包为发布时快照）" if config.IS_CLOUD else "尚未执行增量更新"
            if meta:
                import json as _json
                last = _json.loads(meta[-1].read_text(encoding="utf-8"))
                update_txt = (f"{last.get('updated_at', '')[:19]}  "
                              f"股票 {last.get('stocks', '-')} 只  用时 {last.get('elapsed_sec', '-')} 秒")
            with c1:
                st.markdown(
                    "- 价格口径：后复权（真实价 = 后复权价 ÷ 复权因子）\n"
                    "- 撮合规则：T 日收盘出信号，T+1 开盘成交\n"
                    "- 交易限制：T+1、涨跌停、停牌顺延、退市强平\n"
                    "- 费用：佣金万三（最低 5 元）／印花税万五／过户费十万分之一／滑点可设"
                )
            with c2:
                st.markdown(
                    f"- 日线记录：{info['rows']:,} 行，股票 {info['stocks']:,} 只\n"
                    f"- 数据区间：{info['start']} ~ {info['end']}\n"
                    f"- 最近更新：{update_txt}\n"
                    "- 数据校验：六项规则，致命问题中止、个别异常仅告警"
                )
            st.caption("提示：A 股全市场动量历史收益为负，动量类策略建议配合沪深300 等大市值股票池使用；"
                       "低波动与买入持有可作为首轮对照。")
            st.stop()
            return

        res = runs[-1]["res"]
        m = res.metrics

        st.markdown("#### 绩效指标看板")
        kpi_row([
            ("累计收益率", fmt_pct(m.get("累计收益率")),
             "up" if m.get("累计收益率", 0) >= 0 else "down"),
            ("年化收益率", fmt_pct(m.get("年化收益率")),
             "up" if m.get("年化收益率", 0) >= 0 else "down"),
            ("最大回撤", fmt_pct(m.get("最大回撤")), "down"),
            ("夏普比率", f"{m.get('夏普比率', 0):.2f}", ""),
            ("胜率", fmt_pct(m.get("胜率")), ""),
            ("年化换手率", f"{m.get('年化换手率', 0):.2f}", ""),
        ])

        sub = st.columns(4)
        sub[0].caption(f"卡玛比率 {m.get('卡玛比率', 0):.2f}　盈亏比 {m.get('盈亏比', 0):.2f}")
        sub[1].caption(f"交易笔数 {m.get('交易笔数', 0)}　总费用 {m.get('总费用', 0):,.0f} 元")
        sub[2].caption(f"区间 {m.get('起止', '-')}")
        sub[3].caption(f"耗时 {res.elapsed:.1f}s　股票池 {res.universe_size} 只")
        if m.get("回撤开始"):
            st.caption(f"最大回撤区间：{m.get('回撤开始')} → {m.get('回撤结束')}，"
                       f"修复日：{m.get('回撤修复', '-')}")
        if res.run_id:
            st.caption(f"本次留痕：`{res.run_id}`（可在「回测实验室」「学习模式」逐步复查）")

        from web.views.common import nav_fig
        st.plotly_chart(nav_fig(res.nav, height=620), width="stretch")

        t1, t2, t3 = st.tabs(["期末持仓", "交易明细", "调仓记录"])
        with t1:
            hold = pd.DataFrame(getattr(res, "final_holdings", []))
            if len(hold):
                hold = hold.rename(columns={
                    "code": "代码", "name": "名称", "shares": "股数", "price": "现价",
                    "value": "市值", "cost": "成本", "pnl_pct": "浮动盈亏"})
                if "浮动盈亏" in hold:
                    hold["浮动盈亏"] = (hold["浮动盈亏"] * 100).round(2).astype(str) + "%"
                df_show(hold)
            else:
                st.caption("期末空仓")
        with t2:
            if len(res.trades):
                td = res.trades.sort_values("date", ascending=False).rename(columns={
                    "date": "日期", "code": "代码", "name": "名称", "side": "方向",
                    "price": "成交价", "shares": "股数", "amount": "金额", "fee": "费用",
                    "reason": "原因"})
                td["方向"] = td["方向"].map({"buy": "买入", "sell": "卖出"}).fillna(td["方向"])
                td["日期"] = pd.to_datetime(td["日期"]).dt.strftime("%Y-%m-%d")
                df_show(td, height=380)
            else:
                st.caption("无成交记录")
        with t3:
            df_show(res.holdings.rename(columns={"date": "调仓日", "equity": "组合市值"}), height=380)

        st.markdown("#### 结果导出")
        st.caption(f"已保存至：{st.session_state.get('last_export', '-')}")
        if st.session_state.get("last_export") and Path(st.session_state["last_export"]).exists():
            st.download_button(
                "下载 Excel", Path(st.session_state["last_export"]).read_bytes(),
                file_name="回测结果.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        with st.expander("运行配置与数据口径"):
            st.json({
                "策略": res.request.strategy, "参数": res.request.params,
                "调仓频率": res.request.rebalance, "持仓数量": res.request.hold_num,
                "单票上限": res.request.max_weight, "股票池": res.request.pool,
                "初始资金": res.request.cash, "佣金": res.request.commission,
                "滑点": res.request.slippage, "留痕目录": res.run_dir,
                "价格口径": "后复权（收益率计算）；成交按真实价 = 后复权价 / 复权因子",
                "撮合规则": "T日收盘出信号，T+1开盘成交；涨跌停/停牌/退市按方案规则处理",
            })
