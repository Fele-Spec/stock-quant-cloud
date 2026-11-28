"""数据中心：平台实际使用的数据、质量检查与单只股票逐日明细。

所有数字与表格都来自真实 Parquet 数据仓 / 原始数据文件，查询语句随页面展示。
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
from engine import data_audit as da
from web.views.common import df_show, fmt_pct, kpi_row, page_header, sql_block

TTL = 600


@st.cache_data(show_spinner=False, ttl=TTL)
def _overview():
    return da.overview()


@st.cache_data(show_spinner=False)
def _boards():
    return da.board_counts()


@st.cache_data(show_spinner=False)
def _markets():
    return da.market_totals()


@st.cache_data(show_spinner=False)
def _status():
    return da.status_counts()


@st.cache_data(show_spinner=False, ttl=TTL)
def _dup():
    return da.dup_check()


@st.cache_data(show_spinner=False, ttl=TTL)
def _missing():
    return da.missing_check()


@st.cache_data(show_spinner=False, ttl=TTL)
def _price_anom():
    return da.price_anomaly()


@st.cache_data(show_spinner=False, ttl=TTL)
def _vol_anom(days: int):
    return da.volume_anomaly(days=days)


@st.cache_data(show_spinner=False, ttl=TTL)
def _adj():
    return da.adj_summary()


@st.cache_data(show_spinner=False, ttl=TTL)
def _div():
    return da.dividend_summary()


@st.cache_data(show_spinner=False, ttl=TTL)
def _suspend():
    return da.suspend_summary()


@st.cache_data(show_spinner=False, ttl=TTL)
def _st():
    return da.st_summary()


@st.cache_data(show_spinner=False)
def _index():
    return da.index_summary()


@st.cache_data(show_spinner=False)
def _stock_options():
    return da.stock_options()


def render() -> None:
    page_header("数据中心", "平台实际使用的数据全貌：规模、来源、版本、质量检查，以及任意股票任意日期的"
                          "原始行情 / 清洗后行情 / 复权行情。")
    ov = _overview()
    kpi_row([
        ("股票数量", f"{ov['codes']:,}", ""),
        ("历史行情总记录", f"{ov['rows']:,}", ""),
        ("数据起止", f"{ov['start']} ~ {ov['end']}", ""),
        ("数据仓体积", f"{ov['warehouse_mb']:,.0f} MB", ""),
    ])
    c1, c2, c3, c4 = st.columns(4)
    c1.caption(f"原始数据：{ov['raw_mb']:,.0f} MB / {ov['raw_files']:,} 个文件")
    c2.caption(f"按年分区：{ov['years']} 个年份")
    c3.caption(f"数据版本：`{ov['data_version']}`")
    c4.caption(f"引擎版本：`{ov['engine_version']}`")

    tab_overview, tab_quality, tab_detail = st.tabs(
        ["数据概览与来源", "数据质量检查", "单股明细查询"])

    # ------------------------------------------------------------ 概览
    with tab_overview:
        st.markdown("#### 市场与板块分布")
        a, b = st.columns(2)
        with a:
            st.caption("按市场")
            df_show(_markets().rename(columns={"市场": "市场"}))
        with b:
            st.caption("上市 / 退市")
            df_show(_status().rename(columns={"status": "状态", "数量": "数量"}))
        st.caption("按市场 × 板块")
        df_show(_boards().rename(columns={"board": "板块"}))

        st.markdown("#### 数据来源与更新")
        src = pd.DataFrame([
            {"项目": "行情数据", "内容": "东方财富 K 线接口（不复权 fqt=0 + 后复权 fqt=2 两套）",
             "落盘位置": "data/raw/em/kline/*.parquet"},
            {"项目": "数据仓", "内容": "Parquet 按年分区 + DuckDB 直查",
             "落盘位置": "data/warehouse/ods_daily/year=*/data.parquet"},
            {"项目": "复权因子", "内容": "接口后复权价 ÷ 不复权价，经中位数平滑 + 单调累计后重建",
             "落盘位置": "data/warehouse/dim_adj_factor.parquet"},
            {"项目": "元数据", "内容": "akshare：指数成分、风险警示快照、退市清单",
             "落盘位置": "data/warehouse/dim_*.parquet"},
            {"项目": "建库时间", "内容": ov["built_at"] or "未知", "落盘位置": "data/meta/build_info.json"},
            {"项目": "增量更新", "内容": (f"最近一次 {ov['last_update'].get('updated_at', '')[:19]}，"
                                     f"校验{'通过' if ov['last_update'].get('validation_ok') else '见日志'}")
             if ov["last_update"] else "尚未执行增量更新",
             "落盘位置": "data/meta/update_*.json"},
        ])
        df_show(src)

        st.markdown("#### 维度表覆盖情况")
        adj = _adj()
        div = _div()
        sus = _suspend()
        st_info = _st()
        idx = _index()
        rows = [
            {"数据项": "复权因子 dim_adj_factor", "记录数": f"{adj['rows']:,}",
             "覆盖": f"{adj['codes']:,} 只", "状态": "已接入",
             "说明": f"因子范围 {adj['min']} ~ {adj['max']}"},
            {"数据项": "分红送转 dim_dividend",
             "记录数": f"{div.get('events', 0):,}" if div.get("available") else "-",
             "覆盖": f"{div.get('codes', 0):,} 只" if div.get("available") else "-",
             "状态": "已接入（推导口径）" if div.get("available") else "未接入",
             "说明": (f"由复权因子阶跃反解，{div.get('start')} ~ {div.get('end')}"
                      if div.get("available") else "—")},
            {"数据项": "停复牌 dim_suspend",
             "记录数": f"{sus.get('rows', 0):,}" if sus.get("available") else "-",
             "覆盖": f"{sus.get('codes', 0):,} 只" if sus.get("available") else "-",
             "状态": "未接入（以当日无行情隐式判定）" if not sus.get("available") else "已接入",
             "说明": sus.get("note", "")},
            {"数据项": "风险警示 dim_st_history",
             "记录数": f"{st_info.get('count', 0):,}" if st_info.get("available") else "-",
             "覆盖": f"{st_info.get('count', 0):,} 只" if st_info.get("available") else "-",
             "状态": "仅当前快照" if st_info.get("available") else "未接入",
             "说明": st_info.get("note", "—")},
        ]
        df_show(pd.DataFrame(rows))

        if len(idx):
            st.markdown("#### 指数成分（当前快照）")
            df_show(idx)
        if div.get("available") and len(div.get("recent", [])):
            st.markdown("#### 最近除权除息事件（推导）")
            recent = div["recent"].copy()
            recent["ex_date"] = recent["ex_date"].dt.strftime("%Y-%m-%d")
            df_show(recent.rename(columns={"code": "代码", "ex_date": "除权日",
                                           "factor_prev": "前因子", "factor_curr": "后因子",
                                           "adj_ratio": "因子变化"}), height=300)
        st.caption("说明：数据仓只存后复权价，真实价 = 后复权价 ÷ 复权因子；"
                   "分红送转数据为因子阶跃推导值，仅用于核对，不参与撮合计算。")

    # ------------------------------------------------------------ 质量检查
    with tab_quality:
        st.markdown("#### 重复数据")
        dup = _dup()
        c1, c2 = st.columns([1, 3])
        c1.metric("重复 (代码,日期) 键", f"{dup['count']:,}")
        with c2:
            if dup["count"]:
                df_show(dup["sample"])
            else:
                st.success("未发现重复记录（每只股票每个交易日仅一条）。")

        st.markdown("#### 缺失数据（以交易日历为基准）")
        miss = _missing()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("存在缺口的股票", f"{miss['stocks_with_gap']:,}")
        c2.metric("缺口交易日合计（含停牌）", f"{miss['total_gap_days']:,}")
        c3.metric("缺口 >100 天的股票", f"{miss['big_gap_stocks']:,}")
        c4.metric("参与核对股票", f"{miss['checked_stocks']:,}")
        st.caption(miss["note"])
        st.caption("平台撮合把「当日无行情」视为停牌：委托顺延到复牌日，不会凭空成交，"
                   "因此缺口不会凭空产生收益或亏损。")
        if miss["stocks_with_gap"]:
            df_show(miss["sample"].rename(columns={
                "code": "代码", "s": "首个交易日", "e": "末个交易日",
                "n": "实际行数", "expected": "应有交易日", "gap": "缺口天数"}), height=320)

        st.markdown("#### 异常价格")
        pa = _price_anom()
        c1, c2 = st.columns([1, 3])
        c1.metric("价格逻辑异常记录", f"{pa['count']:,}")
        with c2:
            st.caption("判定规则：最高价 < 最低价；开/收/高/低 ≤ 0；开/收超出当日最高最低价 0.1% 以上。")
            if pa["count"]:
                df_show(pa["sample"])
            else:
                st.success("未发现异常价格记录。")

        st.markdown("#### 异常成交量")
        days = st.slider("扫描窗口（最近 N 天）", 5, 250, 60, 5,
                         help="全表 1,800 万行逐行校验较慢，默认扫最近 60 天；可按需放大窗口。")
        va = _vol_anom(int(days))
        c1, c2 = st.columns([1, 3])
        c1.metric(f"近 {days} 天量价背离", f"{va['count']:,}")
        with c2:
            st.caption("判定规则：用 成交额 ÷ 成交量 得到均价，应落在当日真实价区间内（±10%）；"
                       f"另有 {va['zero_volume']} 条「成交量为 0 但成交额 > 0」的记录。")
            if va["count"]:
                df_show(va["sample"])
            else:
                st.success(f"近 {days} 天未发现量价单位异常。")

        st.markdown("#### 复权因子与连续性")
        adj = _adj()
        c1, c2, c3 = st.columns(3)
        c1.metric("因子记录", f"{adj['rows']:,}")
        c2.metric("覆盖股票", f"{adj['codes']:,}")
        c3.metric("大幅除权事件（因子×1.5 以上）", f"{adj['big_events']:,}")
        st.caption("后复权因子经「5 日中位数平滑 + 按证券单调累计」处理，"
                   "因此不会出现因子回落造成的假亏损（送转在净值上连续）。")

    # ------------------------------------------------------------ 单股明细
    with tab_detail:
        opts = _stock_options()
        st.markdown("#### 选择股票与日期")
        col1, col2, col3 = st.columns([1.2, 1, 1])
        labels = (opts["code"] + " " + opts["name"].fillna("") + " · " + opts["board"].fillna(""))
        pick = col1.selectbox("股票（可输入代码/名称筛选）", range(len(opts)),
                              format_func=lambda i: labels.iloc[i])
        code = opts.iloc[pick]["code"]
        default_day = pd.Timestamp(config.DEFAULT_END).date()
        day = col2.date_input("交易日", value=default_day)
        window = col3.number_input("前后展示天数", 1, 30, 5, 1)

        snap = da.sample_rows(code, str(day))
        st.markdown(f"#### {code} {opts.iloc[pick]['name']} @ {day}")
        if snap.get("raw") is None:
            st.warning("原始数据文件中没有该交易日的记录（可能停牌/未上市/已退市）。")
        else:
            r = snap["raw"]
            c = snap.get("clean") or {}
            cols = st.columns(4)
            cols[0].metric("原始收盘价", f"{r.get('close_raw', float('nan')):.2f}")
            cols[1].metric("后复权收盘价", f"{c.get('close', float('nan')):.2f}" if c else "-")
            cols[2].metric("复权因子", f"{c.get('adj_factor', float('nan')):.4f}" if c else "-")
            cols[3].metric("成交额", f"{r.get('amount', 0)/1e4:,.0f} 万元")

        detail = da.stock_snapshot(code, str(day), int(window))
        st.markdown(f"##### ① 原始行情（{da.RAW_SOURCE.get('kind', '原始文件')}）")
        if len(detail["raw"]):
            raw = detail["raw"].copy()
            raw["trade_date"] = raw["trade_date"].dt.strftime("%Y-%m-%d")
            cols_show = [x for x in ["trade_date", "open_raw", "high_raw", "low_raw", "close_raw",
                                     "volume", "amount", "fetched_at"] if x in raw.columns]
            df_show(raw[cols_show].rename(columns={
                "trade_date": "日期", "open_raw": "开盘(不复权)", "high_raw": "最高(不复权)",
                "low_raw": "最低(不复权)", "close_raw": "收盘(不复权)", "volume": "成交量(手)",
                "amount": "成交额(元)", "fetched_at": "抓取时间"}))
            sql_block(detail["sql"]["raw"], "原始文件路径")
        else:
            st.info("该股票没有原始数据文件。")

        st.markdown("##### ② 清洗后行情（数据仓 ods_daily，后复权口径）")
        if len(detail["clean"]):
            cl = detail["clean"].copy()
            cl["trade_date"] = cl["trade_date"].dt.strftime("%Y-%m-%d")
            cl["真实收盘价"] = (cl["close"] / cl["adj_factor"]).round(2)
            df_show(cl.rename(columns={
                "trade_date": "日期", "open": "开盘(后复权)", "high": "最高(后复权)",
                "low": "最低(后复权)", "close": "收盘(后复权)", "volume": "成交量(股)",
                "amount": "成交额(元)", "is_suspend": "停牌标记",
                "adj_factor": "复权因子"})[
                ["日期", "开盘(后复权)", "最高(后复权)", "最低(后复权)", "收盘(后复权)",
                 "真实收盘价", "成交量(股)", "成交额(元)", "复权因子", "停牌标记"]])
            st.caption("真实收盘价 = 后复权收盘价 ÷ 复权因子，应与①中不复权收盘价一致，可用于交叉校验。")
            sql_block(detail["sql"]["clean"])
        else:
            st.info("数据仓中该股票无记录。")

        st.markdown("##### ③ 复权因子与除权事件")
        if len(detail["clean"]):
            adj_df = detail["clean"][["trade_date", "adj_factor"]].copy()
            adj_df["trade_date"] = adj_df["trade_date"].dt.strftime("%Y-%m-%d")
            adj_df["因子日变化"] = adj_df["adj_factor"].pct_change().round(6)
            df_show(adj_df.rename(columns={"trade_date": "日期", "adj_factor": "复权因子"}),
                    height=260)
        if len(detail["div"]):
            dv = detail["div"].copy()
            dv["ex_date"] = dv["ex_date"].dt.strftime("%Y-%m-%d")
            df_show(dv.rename(columns={"code": "代码", "ex_date": "除权除息日",
                                       "factor_prev": "前因子", "factor_curr": "后因子",
                                       "adj_ratio": "因子变化"}), height=240,
                    caption="该股票历史上的除权除息事件（由因子阶跃推导）")
        else:
            st.caption("该股票没有推导出的除权除息事件。")
