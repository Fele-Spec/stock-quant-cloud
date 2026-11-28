"""绩效计算：净值序列 + 交易流水 -> 指标。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config


def drawdown(nav: np.ndarray) -> np.ndarray:
    peak = np.maximum.accumulate(nav)
    return nav / np.where(peak > 0, peak, 1.0) - 1.0


def max_drawdown(nav: np.ndarray) -> tuple[float, int, int]:
    dd = drawdown(nav)
    i = int(np.argmin(dd))
    peak_idx = int(np.argmax(nav[: i + 1])) if i > 0 else 0
    return float(dd[i]), peak_idx, i


def metrics(nav: pd.Series, trades: pd.DataFrame, benchmark: pd.Series | None = None,
            rf: float = config.RISK_FREE_RATE, avg_equity: float | None = None,
            realized: list[float] | None = None) -> dict:
    index = nav.index if isinstance(nav, pd.Series) else None
    nav = np.asarray(nav, dtype=float)
    n = len(nav)
    if n < 2 or nav[0] <= 0:
        return {}

    total = nav[-1] / nav[0] - 1
    years = max(n / config.TRADING_DAYS_PER_YEAR, 1e-9)
    annual = (nav[-1] / nav[0]) ** (1 / years) - 1
    rets = np.diff(nav) / nav[:-1]
    rets = rets[np.isfinite(rets)]
    vol = float(np.std(rets, ddof=1) * np.sqrt(config.TRADING_DAYS_PER_YEAR)) if len(rets) > 2 else 0.0
    sharpe = (annual - rf) / vol if vol > 1e-9 else 0.0
    mdd, peak_i, trough_i = max_drawdown(nav)
    calmar = annual / abs(mdd) if mdd < -1e-9 else 0.0
    win_days = float((rets > 0).mean()) if len(rets) else 0.0

    out = {
        "累计收益率": float(total),
        "年化收益率": float(annual),
        "年化波动率": vol,
        "最大回撤": float(mdd),
        "夏普比率": float(sharpe),
        "卡玛比率": float(calmar),
        "日胜率": win_days,
        "交易日数": int(n),
        "回撤开始": None,
        "回撤结束": None,
    }
    if index is not None and isinstance(index, pd.DatetimeIndex):
        out["回撤开始"] = str(index[peak_i].date())
        out["回撤结束"] = str(index[trough_i].date())
        # 回撤修复日：跌破后首次回到前高的日期
        peak_val = nav[peak_i]
        after = np.flatnonzero(nav[trough_i:] >= peak_val)
        out["回撤修复"] = str(index[trough_i + int(after[0])].date()) if len(after) else "尚未修复"

    pnls = [float(x) for x in (realized or [])]
    n_trades = len(pnls)
    if n_trades:
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        out["交易笔数"] = int(n_trades)
        out["胜率"] = float(len(wins) / n_trades)
        avg_win = float(np.mean(wins)) if wins else 0.0
        avg_loss = abs(float(np.mean(losses))) if losses else 0.0
        out["盈亏比"] = float(avg_win / avg_loss) if avg_loss > 1e-9 else 0.0
    else:
        out.update({"交易笔数": 0, "胜率": 0.0, "盈亏比": 0.0})

    if trades is not None and len(trades):
        t = trades.copy()
        out["总费用"] = float(t["fee"].sum())

        # 年化换手率 = 年度单边买入金额 / 平均持仓市值
        t["date"] = pd.to_datetime(t["date"])
        buy_amt = float(t.loc[t["side"] == "buy", "amount"].sum())
        base_equity = float(avg_equity) if avg_equity else float(np.mean(nav)) * config.DEFAULT_CASH
        out["年化换手率"] = float((buy_amt / years) / base_equity) if base_equity > 0 else 0.0
    else:
        out.update({"总费用": 0.0, "年化换手率": 0.0})

    if benchmark is not None and len(benchmark) == len(nav):
        b = np.asarray(benchmark, dtype=float)
        if b[0] > 0:
            b_total = b[-1] / b[0] - 1
            b_annual = (b[-1] / b[0]) ** (1 / years) - 1
            out["基准累计收益率"] = float(b_total)
            out["基准年化收益率"] = float(b_annual)
            out["超额收益"] = float(total - b_total)
            out["基准最大回撤"] = float(max_drawdown(b)[0])
    return out
