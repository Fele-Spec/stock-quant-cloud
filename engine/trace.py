"""回测全链路留痕：把一次回测的每一步中间结果落盘，供界面与教学溯源。

记录内容
--------
- 选股明细（每个调仓日）：股票池规模、各过滤条件淘汰数量、候选评分、入选名单与权重
- 交易信号：生成日、执行日、方向、目标权重、依据评分与当日价格
- 交易订单：目标股数、成交状态、未成交原因（停牌顺延/涨停/跌停/T+1/资金不足/不足一手）
- 成交记录：成交价、股数、金额、佣金/过户费/印花税/滑点成本
- 每日账户：现金、持仓市值、总资产、净值、当日收益、回撤、持仓数量、当日买卖金额与费用
- 每日持仓：代码、名称、股数、现价、市值、成本、浮动盈亏、权重

一次回测对应 output/runs/<run_id>/ 一个目录，任何界面都只读这里的真实记录。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

import config

ENGINE_VERSION = "1.2.0"


def data_version() -> str:
    """数据仓版本号：取建库时间 + 记录数，便于回测结果溯源到数据快照。"""
    info_p = config.META_DIR / "build_info.json"
    if not info_p.exists():
        return "unknown"
    try:
        info = json.loads(info_p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return "unknown"
    built = str(info.get("built_at", ""))[:19].replace("-", "").replace(":", "").replace("T", "-")
    return f"wh-{built}-{info.get('rows', 0)}"


def new_run_id(prefix: str = "run") -> str:
    return f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}"


@dataclass
class RunTrace:
    run_id: str
    request: dict
    meta: dict = field(default_factory=dict)
    selections: list[dict] = field(default_factory=list)
    signals: list[dict] = field(default_factory=list)
    orders: list[dict] = field(default_factory=list)
    fills: list[dict] = field(default_factory=list)
    daily: list[dict] = field(default_factory=list)
    positions: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------ 记录
    def add_selection(self, rec: dict) -> None:
        self.selections.append(rec)

    def add_signal(self, rec: dict) -> None:
        self.signals.append(rec)

    def add_order(self, rec: dict) -> None:
        self.orders.append(rec)

    def add_fill(self, rec: dict) -> None:
        self.fills.append(rec)

    def add_daily(self, rec: dict) -> None:
        self.daily.append(rec)

    def add_position(self, rec: dict) -> None:
        self.positions.append(rec)

    # ------------------------------------------------------------ 落盘
    def to_frames(self) -> dict[str, pd.DataFrame]:
        def frame(rows: list[dict]) -> pd.DataFrame:
            return pd.DataFrame(rows) if rows else pd.DataFrame()

        return {
            "orders": frame(self.orders),
            "fills": frame(self.fills),
            "daily": frame(self.daily),
            "positions": frame(self.positions),
            "signals": frame(self.signals),
        }

    def save(self, out_dir: Path | None = None) -> Path:
        out_dir = Path(out_dir) if out_dir else (config.OUTPUT_DIR / "runs" / self.run_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        frames = self.to_frames()
        for name, df in frames.items():
            df.to_parquet(out_dir / f"{name}.parquet", index=False, compression="zstd")
        payload = {
            "run_id": self.run_id,
            "request": self.request,
            "meta": self.meta,
            "selections": self.selections,
            "notes": self.notes,
            "engine_version": ENGINE_VERSION,
            "data_version": self.meta.get("data_version", data_version()),
        }
        (out_dir / "trace.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return out_dir


# ---------------------------------------------------------------- 读取
def load_run(run_id_or_dir: str | Path) -> dict[str, Any]:
    """读取一次回测的全部留痕，返回 dict（缺失的文件返回空 DataFrame）。"""
    d = Path(run_id_or_dir)
    if not d.is_absolute():
        d = config.OUTPUT_DIR / "runs" / d
    out: dict[str, Any] = {"dir": d, "run_id": d.name}
    tj = d / "trace.json"
    if tj.exists():
        payload = json.loads(tj.read_text(encoding="utf-8"))
        out.update(payload)
    for name in ("orders", "fills", "daily", "positions", "signals"):
        p = d / f"{name}.parquet"
        out[name] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    for name in ("nav", "trades", "metrics"):
        p = d / f"{name}.parquet" if name != "metrics" else d / "metrics.json"
        if name == "metrics":
            out[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        else:
            out[name] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    return out


def list_runs(limit: int = 50) -> list[dict]:
    """列出已保存的回测记录（按时间倒序）。"""
    root = config.OUTPUT_DIR / "runs"
    if not root.exists():
        return []
    rows = []
    for d in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:limit]:
        if not d.is_dir() or not (d / "trace.json").exists():
            continue
        try:
            payload = json.loads((d / "trace.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        meta = payload.get("meta", {})
        rows.append({
            "run_id": d.name,
            "created_at": meta.get("created_at", ""),
            "strategy": payload.get("request", {}).get("strategy", ""),
            "rebalance": payload.get("request", {}).get("rebalance", ""),
            "start": payload.get("request", {}).get("start", ""),
            "end": payload.get("request", {}).get("end", ""),
            "total_return": meta.get("total_return"),
            "max_drawdown": meta.get("max_drawdown"),
            "trades": meta.get("trade_count"),
            "dir": str(d),
        })
    return rows
