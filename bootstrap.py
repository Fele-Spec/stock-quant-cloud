"""云端首启引导：下载精简数据包并解包到 data/warehouse。

本机运行时数据仓已存在，本模块直接返回，不做任何事。
云端（Streamlit Cloud / 任意 Python 托管）首次启动时，从 GitHub Release 下载
warehouse_pack.zip（约 82 MB，沪深300+中证500+北交所前 50，2016 年至今），
解包到 data/ 下；之后同一容器的后续重跑直接复用。

可用环境变量覆盖下载地址：
    STOCKQUANT_PACK_URL   （默认指向本仓库的 Release 资产）
"""
from __future__ import annotations

import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MARKER = DATA / "meta" / "cloud_pack.json"

PACK_URL = os.environ.get(
    "STOCKQUANT_PACK_URL",
    "https://github.com/Fele-Spec/stock-quant-cloud/releases/download/v1.0.0/warehouse_pack.zip",
)


def data_ready() -> bool:
    ods = DATA / "warehouse" / "ods_daily"
    if not ods.exists():
        return False
    return any(ods.rglob("*.parquet"))


def pack_info() -> dict:
    if MARKER.exists():
        try:
            return json.loads(MARKER.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def ensure_data(progress=None, log=None) -> dict:
    """确保数据可用；返回数据包信息。progress(0..1, text) 可选。"""
    if data_ready():
        return pack_info()

    DATA.mkdir(parents=True, exist_ok=True)
    zip_path = DATA / "_pack.zip"
    if log:
        log(f"首次启动：正在下载数据包 {PACK_URL}")

    def _hook(blocks: int, block_size: int, total: int) -> None:
        if progress and total > 0:
            done = min(blocks * block_size, total)
            progress(done / total, f"下载数据包 {done/1e6:.0f} / {total/1e6:.0f} MB")

    urllib.request.urlretrieve(PACK_URL, zip_path, reporthook=_hook)
    if progress:
        progress(0.95, "解包数据 ...")
    if log:
        log("解包数据 ...")

    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA)
    zip_path.unlink(missing_ok=True)

    manifest_p = DATA / "warehouse" / "cloud_manifest.json"
    info = {}
    if manifest_p.exists():
        try:
            info = json.loads(manifest_p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            info = {}
    # 兜底：数据包若未带 build_info.json，则用 manifest 生成一份，保证页面能显示数据版本
    build_p = DATA / "meta" / "build_info.json"
    if not build_p.exists() and info:
        build_p.parent.mkdir(parents=True, exist_ok=True)
        build_p.write_text(json.dumps({
            "built_at": info.get("created_at", "").replace(" ", "T"),
            "source": "云端数据包：沪深 300 + 中证 500 当前成分 + 北交所市值前 50",
            "stocks": info.get("codes"),
            "rows": info.get("rows"),
            "start": info.get("start"),
            "pack_version": info.get("pack_version"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    MARKER.write_text(json.dumps({"url": PACK_URL, **info}, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    if progress:
        progress(1.0, "数据就绪")
    return info


def ensure_data_st() -> dict:
    """带 Streamlit 进度界面的版本（供云端 app.py 调用）。"""
    import streamlit as st

    if data_ready():
        return pack_info()
    with st.status("首次启动：准备数据（约 82 MB，只需一次）", expanded=True) as status:
        bar = st.progress(0.0)
        text = st.empty()

        def _p(v: float, msg: str) -> None:
            bar.progress(min(max(v, 0.0), 1.0))
            text.caption(msg)

        try:
            info = ensure_data(progress=_p)
            status.update(label="数据就绪", state="complete", expanded=False)
            return info
        except Exception as exc:  # noqa: BLE001
            status.update(label="数据准备失败", state="error", expanded=True)
            st.error(f"数据包下载失败：{exc}\n\n可稍后刷新页面重试，"
                     f"或设置环境变量 STOCKQUANT_PACK_URL 指向可用的 zip。")
            st.stop()
    return {}
