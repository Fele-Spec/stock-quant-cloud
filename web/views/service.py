"""服务状态页：查看网页服务是否在跑、访问地址、进程链、日志与自启动状态。"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd
import streamlit as st

import config
from web.views.common import df_show, kpi_row, page_header

ROOT = Path(__file__).resolve().parent.parent
STATE = config.META_DIR / "service.json"
STARTUP = Path.home() / "AppData/Roaming/Microsoft/Windows/Start Menu/Programs/Startup"


def _health(port: int) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=3) as r:
            return r.read().decode("utf-8", "ignore").strip().lower() == "ok"
    except Exception:  # noqa: BLE001
        return False


def _state() -> dict:
    if STATE.exists():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _chain(pid: int, depth: int = 6) -> list[str]:
    ps = (f"$id={pid}; for($i=0;$i -lt {depth};$i++){{ "
          f"$p=Get-CimInstance Win32_Process -Filter \"ProcessId=$id\" -ErrorAction SilentlyContinue; "
          f"if(-not $p){{ break }}; \"$($p.ProcessId):$($p.Name)\"; $id=$p.ParentProcessId }}")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=15).stdout
        return [x.strip() for x in out.splitlines() if x.strip()]
    except Exception:  # noqa: BLE001
        return []


def _tail(path: Path, n: int = 40) -> list[str]:
    if not path.exists():
        return []
    try:
        return path.read_text(encoding="utf-8", errors="ignore").splitlines()[-n:]
    except Exception:  # noqa: BLE001
        return []


def render() -> None:
    page_header("服务状态", "网页服务的独立运行情况：访问地址、进程链、端口、日志和开机自启动设置。")
    st_ = _state()
    port = int(st_.get("port") or 8501)
    pid = int(st_.get("pid") or 0)
    running = _health(port)
    chain = _chain(pid) if pid else []
    independent = bool({c.split(":", 1)[-1].lower() for c in chain} &
                       {"wmiprvse.exe", "services.exe", "explorer.exe", "svchost.exe"})

    kpi_row([
        ("运行状态", "运行中" if running else "未运行", "up" if running else "down"),
        ("访问地址", f"http://127.0.0.1:{port}" if running else "-", ""),
        ("进程 PID", str(pid) if pid else "-", ""),
        ("独立运行", "是" if independent else ("否" if running else "-"), ""),
    ])
    if running and independent:
        st.success("服务不在终端/DSH 进程树内：关闭 DSH 或关闭终端都不会停止网页服务。")
    elif running:
        st.warning("服务正在运行，但未确认它在独立进程链中；建议用 start_service.bat 重新启动。")
    else:
        st.error("服务未运行。请运行 start_service.bat（或 tools/service.py start）。")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 启动 / 停止方式")
        st.markdown(
            "- 启动：双击 `start_service.bat`\n"
            "- 停止：双击 `stop_service.bat`\n"
            "- 重启：`tools\\service.py restart`\n"
            "- 状态：`status_service.bat`（含日志尾部）\n"
            "- 开机自启：`install_autostart.bat`（在启动文件夹放一个快捷方式）\n"
            "- 取消自启：`uninstall_autostart.bat`")
        st.caption("服务启动时若 8501 被占用：若占用者就是本平台则直接复用；"
                   "否则自动顺延到 8502~8510，并在状态里显示实际端口。")
        startup_files = list(STARTUP.glob("StockQuantWeb*")) if STARTUP.exists() else []
        st.markdown(f"**开机自启动：** {'已设置' if startup_files else '未设置'}"
                    + (f"（{startup_files[0].name}）" if startup_files else ""))
    with c2:
        st.markdown("#### 进程链")
        if chain:
            df_show(pd.DataFrame({"进程": chain, "层级": [f"第 {i+1} 级" for i in range(len(chain))]}),
                    height=240)
            st.caption("最顶端是系统服务（WmiPrvSE / services.exe）时，说明进程已脱离 DSH 与终端。")
        else:
            st.caption("（未运行或无进程信息）")

    st.markdown("#### 运行参数")
    st.json({
        "端口": port,
        "访问地址": f"http://127.0.0.1:{port}",
        "监听地址": "127.0.0.1（仅本机，不对外网开放）",
        "启动时间": st_.get("started_at", "-"),
        "日志文件": st_.get("log", "-"),
        "应用入口": st_.get("app", str(ROOT / "web" / "app.py")),
    })

    st.markdown("#### 日志尾部（最近 40 行）")
    log_path = Path(st_.get("log") or (config.LOG_DIR / f"service_{port}.log"))
    lines = _tail(log_path, 40)
    if lines:
        st.code("\n".join(lines), language="text")
    else:
        st.caption("暂无日志。")
    if st.button("刷新状态"):
        st.rerun()

    st.markdown("#### 最近一次数据更新日志")
    metas = sorted(config.META_DIR.glob("update_*.json"))
    if metas:
        info = json.loads(metas[-1].read_text(encoding="utf-8"))
        st.json(info)
    else:
        st.caption("尚未执行每日增量更新（可运行 update_data.bat）。")
