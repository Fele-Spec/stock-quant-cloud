"""云端入口：Streamlit Community Cloud / 任意 Python 托管。

首次启动会自动下载精简数据包（沪深300 + 中证500 + 北交所前 50，2016 年至今），
解包到 data/ 后进入平台。本机版请使用 D:\PythonProject\stock-quant。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from web.app import configure_page  # noqa: E402

configure_page()

import bootstrap  # noqa: E402

bootstrap.ensure_data_st()

from web.app import main  # noqa: E402

main(configure=False)