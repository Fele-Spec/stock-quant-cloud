"""A 股量化回测平台 - 网页入口。

页面：回测工作台 / 数据中心 / 回测实验室 / 学习模式 / 服务状态。
本文件只做布局与页面分发，具体逻辑在 web/views/*。
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config as cfg

from web.views import common  # noqa: E402
from web.views import data_center, lab, learn, workbench  # noqa: E402
from web.views import service as service_view  # noqa: E402


def configure_page() -> None:
    st.set_page_config(page_title="A股日线量化回测平台", layout="wide",
                       initial_sidebar_state="expanded")


def main(configure: bool = True) -> None:
    if configure:
        configure_page()
    common.apply_css()

    pages = {
        "回测工作台": workbench.render,
        "数据中心": data_center.render,
        "回测实验室": lab.render,
        "学习模式": learn.render,
    }
    if not cfg.IS_CLOUD:
        pages["服务状态"] = service_view.render

    with st.sidebar:
        st.markdown("### A 股量化回测平台")
        st.caption("云端运行 · 数据子集" if cfg.IS_CLOUD else "本机独立运行 · 不依赖 DSH")
        page = st.radio("页面", list(pages), label_visibility="collapsed")
        st.divider()
        if cfg.IS_CLOUD:
            st.caption("数据：沪深300 + 中证500 + 北交所市值前 50")
            st.caption("完整 5,949 只请使用本机版")
        else:
            try:
                _st = common.read_json(Path(ROOT) / "data" / "meta" / "service.json", {})
                _port = int(_st.get("port") or 8501)
                _running = common.ping_service(_port)
                st.caption(("🟢 服务运行中 " if _running else "🔴 服务未运行 ") + f"· {_port} 端口")
                if _running:
                    st.caption(f"访问地址：http://127.0.0.1:{_port}")
            except Exception:  # noqa: BLE001
                st.caption("服务状态未知")
        st.divider()
        st.caption("数据版本 " + common.data_version_short())

    pages[page]()


if __name__ == "__main__":
    main()
