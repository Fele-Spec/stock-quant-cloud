"""页面公共组件与工具（样式、指标卡、运行记录读取）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import config
from engine import trace as tr

CSS = """
<style>
.block-container {padding-top: 1.0rem; padding-bottom: 1rem; max-width: 100%;}
.kpi {border:1px solid #e6e6e6; border-radius:10px; padding:10px 12px; background:#fafafa;}
.kpi .lbl {font-size:12px; color:#666;}
.kpi .val {font-size:20px; font-weight:600;}
.up {color:#d0021b;} .down {color:#0a8f3c;}
h1 {font-size:22px !important;}
.small {font-size:12px;color:#888;}
.step-title {font-size:15px;font-weight:600;margin:6px 0 2px 0;}
.step-desc {font-size:13px;color:#555;margin-bottom:6px;}
.tag {display:inline-block;padding:1px 6px;border-radius:6px;background:#eef2f7;color:#365;font-size:12px;}
.mono {font-family: Consolas, monospace; font-size:12px;}
</style>
"""


def apply_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def fmt_pct(x, digits: int = 2) -> str:
    if x is None:
        return "-"
    try:
        v = float(x)
    except (TypeError, ValueError):
        return str(x)
    return f"{v*100:.{digits}f}%" if np.isfinite(v) else "-"


def kpi_card(label: str, value: str, cls: str = "") -> str:
    return (f'<div class="kpi"><div class="lbl">{label}</div>'
            f'<div class="val {cls}">{value}</div></div>')


def kpi_row(cards: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(cards))
    for cc, (lbl, val, cls) in zip(cols, cards):
        cc.markdown(kpi_card(lbl, val, cls), unsafe_allow_html=True)


def df_show(df: pd.DataFrame, height: int | None = None, caption: str = "") -> None:
    if df is None or len(df) == 0:
        st.caption(caption or "（无记录）")
        return
    if caption:
        st.caption(caption)
    st.dataframe(df, width="stretch", hide_index=True,
                 height=height if height else min(420, 38 * (len(df) + 1)))


# ---------------------------------------------------------------- 运行记录
def list_runs(limit: int = 60) -> list[dict]:
    return tr.list_runs(limit)


def latest_run_id() -> str | None:
    runs = list_runs(1)
    return runs[0]["run_id"] if runs else None


def pick_run(key: str, label: str = "选择回测记录") -> str | None:
    """回测记录下拉框，返回 run_id。"""
    runs = list_runs()
    if not runs:
        st.info("还没有回测记录。请先到「回测工作台」或本页运行一次回测。")
        return None
    labels = [
        f"{r['run_id']} | {r['strategy']} | {r['start']}~{r['end']} | "
        f"收益 {fmt_pct(r.get('total_return'))}" for r in runs
    ]
    default = 0
    last = st.session_state.get("last_run_id")
    if last:
        for i, r in enumerate(runs):
            if r["run_id"] == last:
                default = i
                break
    idx = st.selectbox(label, range(len(runs)), index=default,
                       format_func=lambda i: labels[i], key=key)
    return runs[idx]["run_id"]


def load_run(run_id: str) -> dict:
    return tr.load_run(run_id)


def nav_fig(nav: pd.DataFrame, height: int = 420):
    """净值 + 回撤两联图（实验室/教学页共用）。"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32],
                        vertical_spacing=0.08)
    idx = pd.to_datetime(nav.index) if not isinstance(nav.index, pd.DatetimeIndex) else nav.index
    fig.add_trace(go.Scatter(x=idx, y=nav["strategy"], name="策略净值",
                             line=dict(color="#b3121f", width=1.8)), row=1, col=1)
    if "benchmark" in nav:
        fig.add_trace(go.Scatter(x=idx, y=nav["benchmark"], name="基准",
                                 line=dict(color="#888", dash="dot")), row=1, col=1)
    if "drawdown" in nav:
        fig.add_trace(go.Scatter(x=idx, y=nav["drawdown"] * 100, name="回撤%",
                                 fill="tozeroy", line=dict(color="#0a8f3c", width=1)), row=2, col=1)
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      hovermode="x unified")
    fig.update_yaxes(title_text="净值", row=1, col=1)
    fig.update_yaxes(title_text="回撤 %", row=2, col=1)
    return fig


def sql_block(sql: str, note: str = "") -> None:
    if note:
        st.caption(note)
    st.code(sql, language="sql")


def read_json(p: Path, default: dict | None = None) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default or {}


def check_table(name: str) -> bool:
    return (config.WAREHOUSE_DIR / f"{name}.parquet").exists()


@st.cache_data(show_spinner=False, ttl=10)
def ping_service(port: int = 8501, timeout: float = 1.5) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=timeout) as r:
            return r.read().decode("utf-8", "ignore").strip().lower() == "ok"
    except Exception:  # noqa: BLE001
        return False


@st.cache_data(show_spinner=False, ttl=300)
def data_version_short() -> str:
    return tr.data_version()


def service_state() -> dict:
    return read_json(config.META_DIR / "service.json", {})
