"""撮合与组合管理：A 股交易规则在后复权口径下落地。

记账口径
--------
数据仓的价格是后复权价（P_hfq），它把送转、分红都还原成连续序列。
若直接用"真实价 × 真实股数"记账，遇到 10 转 10 这类送转就会凭空出现 -50% 的假亏损。
因此持仓以"后复权股数" u 记账：

    市值 = u × P_hfq        真实股数 = u × 复权因子F
    成交金额(元) = 真实股数 × 真实价 = u × P_hfq

u 只在买卖时变化，送转时 P_hfq 连续、u 不变，市值自然连续；
现金仍是元，分红收益体现在后复权价的涨幅里（后复权口径的标准处理）。

交易规则
--------
- T+1：当日买入当日不可卖
- 涨跌停：开盘价触及涨停不可买、触及跌停不可卖（按前收盘价×板块比例，四舍五入两位）
- 停牌：当日无行情视为停牌，委托顺延
- 退市：数据终止日按收盘价强制平仓
- 费用：佣金（最低5元）+ 印花税（卖出）+ 过户费 + 滑点
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

import config
from engine.data_loader import MarketData

if TYPE_CHECKING:  # 仅类型标注，避免循环导入
    from engine.trace import RunTrace


@dataclass
class Position:
    code: str
    units: float = 0.0         # 后复权股数
    cost: float = 0.0          # 每单位成本（元）
    buy_index: int = -1        # 买入交易日下标，用于 T+1


@dataclass
class Trade:
    date: np.datetime64
    code: str
    name: str
    side: str
    price: float               # 真实成交价（元/股）
    shares: int                # 真实股数
    amount: float              # 成交金额（元）
    fee: float
    reason: str = ""


@dataclass
class Account:
    cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    trades: list[Trade] = field(default_factory=list)
    last_price: dict[str, float] = field(default_factory=dict)   # 后复权价缓存
    realized: list[float] = field(default_factory=list)          # 每笔平仓已实现盈亏（元）


class Broker:
    def __init__(self, md: MarketData, cash: float = 1_000_000.0,
                 commission: float = config.COMMISSION_RATE,
                 commission_min: float = config.COMMISSION_MIN,
                 stamp: float = config.STAMP_TAX_RATE,
                 transfer: float = config.TRANSFER_FEE_RATE,
                 slippage: float = config.SLIPPAGE,
                 trace: "RunTrace | None" = None):
        self.md = md
        self.acc = Account(cash=float(cash))
        self.initial_cash = float(cash)
        self.commission = commission
        self.commission_min = commission_min
        self.stamp = stamp
        self.transfer = transfer
        self.slippage = slippage
        self.trace = trace
        self.name_map = {}
        if not md.stock_dim.empty:
            self.name_map = dict(zip(md.stock_dim["code"], md.stock_dim["name"]))
        self._ci_map = {c: i for i, c in enumerate(md.codes)}

    # ------------------------------------------------------------ 估值
    def _ci(self, code: str) -> int:
        return self._ci_map[code]

    def _px(self, i: int, field: str) -> np.ndarray:
        """第 i 日后复权价数组（停牌/未上市为 NaN）。"""
        return getattr(self.md, field)[i]

    def equity(self, i: int, price_kind: str = "close") -> float:
        px = self._px(i, price_kind)
        val = self.acc.cash
        for code, pos in self.acc.positions.items():
            c = self._ci(code)
            p = float(px[c])
            if not np.isfinite(p) or p <= 0:
                p = self.acc.last_price.get(code, pos.cost)
            else:
                self.acc.last_price[code] = p
            val += pos.units * p
        return val

    def _fee_detail(self, amount: float, side: str) -> dict:
        amount = float(amount)
        commission = max(amount * self.commission, self.commission_min) if amount > 0 else 0.0
        transfer = amount * self.transfer
        stamp = amount * self.stamp if side == "sell" else 0.0
        return {"commission": commission, "transfer": transfer, "stamp": stamp,
                "total": commission + transfer + stamp}

    def _fee(self, amount: float, side: str) -> float:
        return self._fee_detail(amount, side)["total"]

    # ------------------------------------------------------------ 留痕
    def _order(self, i: int, code: str, side: str, want_shares: int, status: str,
               reason: str, price_real: float | None = None) -> None:
        if self.trace is None:
            return
        self.trace.add_order({
            "date": str(np.datetime_as_string(self.md.dates[i], unit="D")),
            "code": code, "name": self.name_map.get(code, ""), "side": side,
            "want_shares": int(want_shares), "status": status, "reason": reason,
            "open_price": round(float(price_real), 3) if price_real is not None
            and np.isfinite(price_real) else None,
        })

    def _fill(self, i: int, code: str, side: str, price_real: float, shares: int,
              amount: float, fee_detail: dict, slippage_cost: float, reason: str) -> None:
        if self.trace is None:
            return
        self.trace.add_fill({
            "date": str(np.datetime_as_string(self.md.dates[i], unit="D")),
            "code": code, "name": self.name_map.get(code, ""), "side": side,
            "price": round(float(price_real), 3), "shares": int(shares),
            "amount": round(float(amount), 2),
            "commission": round(float(fee_detail["commission"]), 2),
            "transfer": round(float(fee_detail["transfer"]), 2),
            "stamp": round(float(fee_detail["stamp"]), 2),
            "fee_total": round(float(fee_detail["total"]), 2),
            "slippage_cost": round(float(slippage_cost), 2),
            "reason": reason,
        })

    def _limit_prices(self, i: int, c: int, prev_raw: float) -> tuple[float, float]:
        up = round(prev_raw * (1 + float(self.md.ratio_up[i, c])), 2)
        dn = round(prev_raw * (1 - float(self.md.ratio_dn[i, c])), 2)
        return up, dn

    # ------------------------------------------------------------ 成交
    def _sell(self, i: int, code: str, units: float, px_hfq: float, reason: str,
              base_hfq: float | None = None) -> None:
        c = self._ci(code)
        f = float(self.md.adj[i, c]) or 1.0
        units = min(units, self.acc.positions[code].units)
        amount = units * px_hfq
        fee_detail = self._fee_detail(amount, "sell")
        fee = fee_detail["total"]
        pos = self.acc.positions[code]
        self.acc.realized.append(units * (px_hfq - pos.cost) - fee)
        self.acc.cash += amount - fee
        pos.units -= units
        if pos.units <= 1e-9:
            self.acc.positions.pop(code, None)
        real_price = px_hfq / f
        slip_cost = abs(px_hfq - base_hfq) * units if base_hfq is not None else 0.0
        self.acc.trades.append(Trade(
            date=self.md.dates[i], code=code, name=self.name_map.get(code, ""),
            side="sell", price=round(real_price, 3), shares=int(round(units * f)),
            amount=round(amount, 2), fee=round(fee, 2), reason=reason))
        self._fill(i, code, "sell", real_price, int(round(units * f)), amount,
                   fee_detail, slip_cost, reason)

    def _buy(self, i: int, code: str, units: float, px_hfq: float, reason: str,
             base_hfq: float | None = None) -> None:
        c = self._ci(code)
        f = float(self.md.adj[i, c]) or 1.0
        amount = units * px_hfq
        fee_detail = self._fee_detail(amount, "buy")
        fee = fee_detail["total"]
        self.acc.cash -= amount + fee
        pos = self.acc.positions.get(code)
        if pos is None:
            self.acc.positions[code] = Position(code=code, units=units,
                                                cost=(amount + fee) / units if units else 0.0,
                                                buy_index=i)
        else:
            total = pos.cost * pos.units + amount + fee
            pos.units += units
            pos.cost = total / pos.units
            pos.buy_index = i
        real_price = px_hfq / f
        slip_cost = abs(px_hfq - base_hfq) * units if base_hfq is not None else 0.0
        self.acc.trades.append(Trade(
            date=self.md.dates[i], code=code, name=self.name_map.get(code, ""),
            side="buy", price=round(real_price, 3), shares=int(round(units * f)),
            amount=round(amount, 2), fee=round(fee, 2), reason=reason))
        self._fill(i, code, "buy", real_price, int(round(units * f)), amount,
                   fee_detail, slip_cost, reason)

    # ------------------------------------------------------------ 调仓
    def execute(self, i: int, targets: dict[int, float], reason: str = "调仓") -> None:
        md = self.md
        if i >= md.n_dates:
            return
        px = md.open[i]                                  # 后复权开盘价
        adj = md.adj[i]
        raw_open = np.where(adj > 0, px / np.where(adj > 0, adj, 1.0), np.nan)
        prev_raw = (md.close[i - 1] / np.where(md.adj[i - 1] > 0, md.adj[i - 1], 1.0)) if i > 0 else raw_open
        equity = self.equity(i, "open")
        if equity <= 0:
            return

        # ---- 卖出
        for code, pos in list(self.acc.positions.items()):
            c = self._ci(code)
            price = float(px[c])
            f = float(adj[c])
            raw_px = float(raw_open[c])
            want_sh = int(round(pos.units * f))
            if not np.isfinite(price) or price <= 0 or not md.valid[i, c]:
                self._order(i, code, "sell", want_sh, "未成交", "停牌，委托顺延至复牌", raw_px)
                continue                                  # 停牌 → 顺延
            prev = float(prev_raw[c])
            if np.isfinite(prev) and prev > 0:
                _, dn = self._limit_prices(i, c, prev)
                if raw_px <= dn + 1e-9:                   # 跌停不可卖
                    self._order(i, code, "sell", want_sh, "未成交",
                                f"跌停（开盘价 {raw_px:.2f} ≤ 跌停价 {dn:.2f}），无法卖出", raw_px)
                    continue
            target_w = targets.get(c, 0.0)
            cur_val = pos.units * price
            if target_w <= 0:
                if pos.buy_index >= i:
                    self._order(i, code, "sell", want_sh, "未成交",
                                "T+1 限制：当日买入当日不可卖", raw_px)
                    continue                               # T+1
                self._order(i, code, "sell", want_sh, "已成交", "清仓", raw_px)
                self._sell(i, code, pos.units, price * (1 - self.slippage), reason,
                           base_hfq=price)
            else:
                target_val = target_w * equity
                if cur_val - target_val > max(0.02 * equity, 2000):
                    if pos.buy_index >= i:
                        self._order(i, code, "sell", want_sh, "未成交",
                                    "T+1 限制：当日买入当日不可卖", raw_px)
                        continue
                    units = (cur_val - target_val) / price
                    real_sh = int(units * f // 100 * 100)
                    if real_sh >= 100:
                        self._order(i, code, "sell", real_sh, "已成交",
                                    "减仓至目标权重", raw_px)
                        self._sell(i, code, real_sh / f, price * (1 - self.slippage), reason,
                                   base_hfq=price)
                    else:
                        self._order(i, code, "sell", real_sh, "未成交",
                                    "调减数量不足 100 股（整手限制）", raw_px)

        # ---- 买入
        equity = self.equity(i, "open")
        for c, w in sorted(targets.items(), key=lambda kv: -kv[1]):
            code = md.codes[c]
            price = float(px[c])
            f = float(adj[c])
            raw_px = float(raw_open[c])
            if not np.isfinite(price) or price <= 0 or not md.valid[i, c]:
                self._order(i, code, "buy", 0, "未成交", "停牌，委托顺延至复牌", raw_px)
                continue
            prev = float(prev_raw[c])
            if np.isfinite(prev) and prev > 0:
                up, _ = self._limit_prices(i, c, prev)
                if raw_px >= up - 1e-9:                   # 涨停不可买
                    self._order(i, code, "buy", 0, "未成交",
                                f"涨停（开盘价 {raw_px:.2f} ≥ 涨停价 {up:.2f}），无法买入", raw_px)
                    continue
            pos = self.acc.positions.get(code)
            cur_units = pos.units if pos else 0.0
            want_val = w * equity
            want_units = int(want_val / price * f // 100 * 100) / f if f > 0 else 0.0
            add_units = want_units - cur_units
            if add_units * f < 100:
                self._order(i, code, "buy", int(add_units * f), "未成交",
                            "目标股数不足 100 股（整手限制）", raw_px)
                continue
            cost = add_units * price * (1 + self.slippage)
            fee = self._fee(cost, "buy")
            if cost + fee > self.acc.cash:
                max_units = (self.acc.cash * 0.99) / (price * (1 + self.slippage))
                real_sh = int((max_units + cur_units) * f // 100 * 100)
                add_units = real_sh / f - cur_units
                if add_units * f < 100:
                    self._order(i, code, "buy", 0, "未成交",
                                "可用资金不足（扣除手续费后不足一手）", raw_px)
                    continue
                self._order(i, code, "buy", int(add_units * f), "已成交",
                            "资金不足，按可用资金缩量买入", raw_px)
                self._buy(i, code, add_units, price * (1 + self.slippage), reason,
                          base_hfq=price)
                continue
            self._order(i, code, "buy", int(add_units * f), "已成交", "建仓/补仓至目标权重", raw_px)
            self._buy(i, code, add_units, price * (1 + self.slippage), reason, base_hfq=price)

    # ------------------------------------------------------------ 强制平仓
    def force_close(self, i: int, code: str, reason: str = "退市强平") -> None:
        pos = self.acc.positions.get(code)
        if not pos or pos.units <= 0:
            return
        c = self._ci(code)
        px = float(self.md.close[i, c])
        f = float(self.md.adj[i, c]) or 1.0
        if not np.isfinite(px) or px <= 0:
            px = self.acc.last_price.get(code, pos.cost)
        self._order(i, code, "sell", int(round(pos.units * f)), "已成交",
                    "退市/数据终止，按收盘价强制平仓", px / f)
        self._sell(i, code, pos.units, px * (1 - self.slippage), reason, base_hfq=px)

    def holdings(self, i: int) -> list[dict]:
        rows = []
        px = self.md.close[i]
        adj = self.md.adj[i]
        for code, pos in self.acc.positions.items():
            c = self._ci(code)
            p = float(px[c])
            f = float(adj[c]) or 1.0
            if not np.isfinite(p) or p <= 0:
                p = self.acc.last_price.get(code, pos.cost)
            value = pos.units * p
            cost_hfq = pos.cost
            rows.append({
                "code": code, "name": self.name_map.get(code, ""),
                "shares": int(round(pos.units * f)),
                "price": round(p / f, 3),
                "value": round(value, 2),
                "cost": round(cost_hfq / f, 3),
                "pnl_pct": round(p / cost_hfq - 1, 4) if cost_hfq else 0.0,
            })
        return sorted(rows, key=lambda r: -r["value"])
