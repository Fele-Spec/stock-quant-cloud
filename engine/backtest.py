"""回测调度：信号(T日收盘) -> 成交(T+1开盘) 的事件驱动主循环。"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

import config
from engine import data_loader as dl
from engine import trace as tr
from engine.broker import Broker
from engine.metrics import drawdown, metrics
from engine.strategies import STRATEGIES, Strategy


@dataclass
class BacktestRequest:
    start: str = config.DEFAULT_START
    end: str = config.DEFAULT_END
    strategy: str = "动量轮动"
    params: dict = field(default_factory=dict)
    rebalance: str = "每月"
    hold_num: int = config.DEFAULT_HOLD_NUM
    max_weight: float = config.DEFAULT_MAX_WEIGHT
    cash: float = 1_000_000.0
    commission: float = config.COMMISSION_RATE
    stamp: float = config.STAMP_TAX_RATE
    slippage: float = config.SLIPPAGE
    pool: str = "全市场"
    custom_codes: str = ""
    exclude_st: bool = True
    min_amt: float = 2e7
    min_price: float = 2.0
    min_list_days: int = 120
    benchmark: str = config.DEFAULT_BENCHMARK

    def strategy_params(self) -> dict:
        p = dict(self.params)
        p.update({
            "hold_num": self.hold_num,
            "max_weight": self.max_weight,
            "exclude_st": self.exclude_st,
            "min_amt": self.min_amt,
            "min_price": self.min_price,
            "min_list_days": self.min_list_days,
        })
        return p


@dataclass
class BacktestResult:
    nav: pd.DataFrame
    trades: pd.DataFrame
    holdings: pd.DataFrame
    metrics: dict
    request: BacktestRequest
    elapsed: float = 0.0
    universe_size: int = 0
    run_id: str = ""
    run_dir: str = ""
    trace: tr.RunTrace | None = None


INDEX_POOLS = {"沪深300": "000300", "中证500": "000905", "中证1000": "000852"}


def _pool_codes(req: BacktestRequest) -> list[str] | None:
    if req.pool in INDEX_POOLS:
        idx = INDEX_POOLS[req.pool]
        members = dl.load_index_members()
        if members.empty:
            return None
        codes = members.loc[members["index_code"] == idx, "code"].astype(str).str.zfill(6).tolist()
        return codes or None
    if req.pool == "全市场":
        return None
    codes = [c.strip() for c in str(req.custom_codes).replace("，", ",").split(",") if c.strip()]
    return [c.zfill(6) for c in codes] or None


def run(req: BacktestRequest,
        progress: Callable[[float, str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        save_trace: bool = True,
        run_id: str | None = None) -> BacktestResult:
    t0 = time.time()
    warm_start = (pd.Timestamp(req.start) - pd.Timedelta(days=config.WARMUP_DAYS)).strftime("%Y-%m-%d")
    md = dl.build_matrix(warm_start, req.end)
    pool = _pool_codes(req)
    params = req.strategy_params()
    if pool:
        params["pool_codes"] = pool
    strat = STRATEGIES[req.strategy](md, params)
    strat.prepare()

    trace = tr.RunTrace(run_id=run_id or tr.new_run_id(req.strategy), request=asdict(req))
    trace.meta.update({
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "engine_version": tr.ENGINE_VERSION,
        "data_version": tr.data_version(),
        "warmup_start": warm_start,
        "universe_size": md.n_codes,
        "data_start": str(md.dates[0]),
        "data_end": str(md.dates[-1]),
    })

    broker = Broker(md, cash=req.cash, commission=req.commission, stamp=req.stamp,
                    slippage=req.slippage, trace=trace)
    n = md.n_dates
    start_i = int(np.searchsorted(md.dates, np.datetime64(req.start, "D")))
    nav = np.full(n, np.nan, dtype=float)
    reb = dl.rebalance_mask(md.dates, req.rebalance)

    valid_last = np.where(md.valid.any(axis=0),
                          n - 1 - np.argmax(md.valid[::-1], axis=0),
                          -1)
    pending: dict[int, float] | None = None
    holdings_rows: list[dict] = []
    equity_curve = np.zeros(n)
    fill_ptr = 0

    for i in range(start_i, n):
        if should_stop and should_stop():
            break
        if pending is not None:
            broker.execute(i, pending, reason=f"{req.strategy}调仓")
            pending = None

        # 退市/数据终止：持有标的最后交易日按收盘价强平
        for code in list(broker.acc.positions):
            c = broker._ci(code)
            if valid_last[c] >= 0 and i == valid_last[c] < n - 1:
                broker.force_close(i, code)

        equity = broker.equity(i, "close")
        equity_curve[i] = equity
        nav[i] = equity / req.cash

        # ---- 每日账户与持仓留痕
        day_str = str(np.datetime_as_string(md.dates[i], unit="D"))
        prev_nav = nav[i - 1] if i > start_i and np.isfinite(nav[i - 1]) else np.nan
        new_fills = trace.fills[fill_ptr:]
        day_fills = [f for f in new_fills if f.get("date") == day_str]
        fill_ptr = len(trace.fills)
        buy_amt = sum(f["amount"] for f in day_fills if f["side"] == "buy")
        sell_amt = sum(f["amount"] for f in day_fills if f["side"] == "sell")
        fee_today = sum(f["fee_total"] for f in day_fills)
        mkt_val = equity - broker.acc.cash
        peak = np.nanmax(nav[start_i:i + 1]) if np.isfinite(nav[start_i:i + 1]).any() else nav[i]
        trace.add_daily({
            "date": str(np.datetime_as_string(md.dates[i], unit="D")),
            "cash": round(float(broker.acc.cash), 2),
            "market_value": round(float(mkt_val), 2),
            "equity": round(float(equity), 2),
            "nav": round(float(nav[i]), 6),
            "daily_return": (round(float(nav[i] / prev_nav - 1), 6)
                             if np.isfinite(prev_nav) and prev_nav else None),
            "drawdown": round(float(nav[i] / peak - 1), 6) if peak else 0.0,
            "positions": len(broker.acc.positions),
            "buy_amount": round(float(buy_amt), 2),
            "sell_amount": round(float(sell_amt), 2),
            "fee": round(float(fee_today), 2),
        })
        for h in broker.holdings(i):
            trace.add_position({
                "date": str(np.datetime_as_string(md.dates[i], unit="D")),
                "code": h["code"], "name": h["name"], "shares": h["shares"],
                "price": h["price"], "value": h["value"], "cost": h["cost"],
                "pnl_pct": h["pnl_pct"],
                "weight": round(h["value"] / equity, 6) if equity else None,
            })

        if reb[i] and i < n - 1:
            sel = strat.explain(i)
            pending = strat.select(i)
            exec_date = str(np.datetime_as_string(md.dates[i + 1], unit="D"))
            sel["exec_date"] = exec_date
            sel["generated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            trace.add_selection(sel)
            # ---- 信号：目标组合 + 退出
            close_hfq = md.close[i]
            for c in pending:
                code = md.codes[c]
                trace.add_signal({
                    "date": sel["date"], "exec_date": exec_date,
                    "generated_at": sel["generated_at"],
                    "code": code, "name": strat._name(code),
                    "action": "目标买入" if code not in broker.acc.positions else "维持/加仓",
                    "target_weight": round(float(pending[c]), 4),
                    "close_hfq": round(float(close_hfq[c]), 4),
                    "close_real": round(float(close_hfq[c] / (md.adj[i, c] or 1.0)), 3),
                })
            for code in broker.acc.positions:
                c = broker._ci(code)
                if c not in pending:
                    trace.add_signal({
                        "date": sel["date"], "exec_date": exec_date,
                        "generated_at": sel["generated_at"],
                        "code": code, "name": strat._name(code),
                        "action": "退出（不在目标组合）",
                        "target_weight": 0.0,
                        "close_hfq": round(float(close_hfq[c]), 4),
                        "close_real": round(float(close_hfq[c] / (md.adj[i, c] or 1.0)), 3),
                    })
            holdings_rows.append({"date": pd.Timestamp(md.dates[i]), "equity": round(equity, 2)})

        if progress and (i % 20 == 0 or i == n - 1):
            pct = (i - start_i + 1) / max(n - start_i, 1)
            progress(min(1.0, pct), f"{pd.Timestamp(md.dates[i]).date()} 净值 {nav[i]:.4f}")

    done = np.isfinite(nav)
    nav = pd.Series(nav[done], index=pd.to_datetime(md.dates[done]))
    equity_curve = equity_curve[done]
    nav.name = "strategy"

    # 基准
    bench = dl.load_benchmark(req.benchmark)
    bench_series = None
    if not bench.empty:
        b = bench.set_index("trade_date")["close"].reindex(nav.index).ffill().bfill()
        if b.notna().any() and b.iloc[0] > 0:
            bench_series = (b / b.iloc[0]).astype(float)
    nav_df = pd.DataFrame({"strategy": nav})
    if bench_series is not None:
        nav_df["benchmark"] = bench_series
    nav_df["drawdown"] = drawdown(nav_df["strategy"].to_numpy())

    trades_df = pd.DataFrame([{
        "date": pd.Timestamp(t.date), "code": t.code, "name": t.name, "side": t.side,
        "price": t.price, "shares": t.shares, "amount": t.amount, "fee": t.fee,
        "reason": t.reason,
    } for t in broker.acc.trades])
    if not trades_df.empty:
        trades_df = trades_df.sort_values("date").reset_index(drop=True)

    hold_df = pd.DataFrame(holdings_rows)

    # 末日照持仓快照
    last_i = int(np.max(np.flatnonzero(done))) if done.any() else 0
    final_hold = broker.holdings(last_i)
    m = metrics(nav, trades_df,
                nav_df["benchmark"].to_numpy() if "benchmark" in nav_df else None,
                avg_equity=float(np.mean(equity_curve)) if len(equity_curve) else None,
                realized=broker.acc.realized)
    if m:
        m["期末持仓数"] = len(final_hold)
        m["起止"] = f"{nav.index[0].date()} ~ {nav.index[-1].date()}"
    result = BacktestResult(nav=nav_df, trades=trades_df, holdings=hold_df, metrics=m,
                            request=req, elapsed=time.time() - t0,
                            universe_size=md.n_codes, run_id=trace.run_id, trace=trace)
    result.final_holdings = final_hold  # type: ignore[attr-defined]

    # ---- 留痕落盘：一次回测一个目录，界面只读这里
    trace.meta.update({
        "elapsed_sec": round(time.time() - t0, 2),
        "total_return": round(float(m.get("累计收益率", 0)), 6) if m else None,
        "max_drawdown": round(float(m.get("最大回撤", 0)), 6) if m else None,
        "trade_count": int(len(trades_df)),
        "rebalance_count": len(trace.selections),
        "start_i": int(start_i),
        "dates": n,
        "holdings_final": len(final_hold),
        "metrics": m,
    })
    if save_trace:
        out = trace.save()
        result.run_dir = str(out)
        nav_df.to_parquet(out / "nav.parquet", compression="zstd")
        if len(trades_df):
            trades_df.to_parquet(out / "trades.parquet", index=False, compression="zstd")
        (out / "metrics.json").write_text(
            __import__("json").dumps(m, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return result

