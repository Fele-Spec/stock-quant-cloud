"""策略层：统一的选股接口 + 五个内置策略。

策略只依赖 MarketData 矩阵，看不到文件与数据库；
新增策略只需继承 Strategy 并注册到 STRATEGIES。
"""
from __future__ import annotations

import numpy as np

from engine.data_loader import MarketData


def _rolling_mean(mat: np.ndarray, n: int) -> np.ndarray:
    nan_mask = np.isnan(mat)
    filled = np.where(nan_mask, 0.0, mat)
    cs = np.cumsum(filled, axis=0, dtype=np.float64)
    cnt = np.cumsum((~nan_mask).astype(np.float64), axis=0)
    out = np.full_like(mat, np.nan, dtype=np.float32)
    out[n:] = (cs[n:] - cs[:-n]) / np.maximum(cnt[n:] - cnt[:-n], 1)
    good = (cnt[n:] - cnt[:-n]) < n * 0.6      # 数据太稀疏视为无效
    out[n:][good] = np.nan
    return out


class Strategy:
    name = "base"
    desc = ""

    def __init__(self, md: MarketData, params: dict | None = None):
        self.md = md
        self.p = dict(params or {})
        self.hold_num = int(self.p.get("hold_num", 20))
        self.max_weight = float(self.p.get("max_weight", 0.10))
        self.min_amt = float(self.p.get("min_amt", 2e7))
        self.min_price = float(self.p.get("min_price", 2.0))
        self.min_list_days = int(self.p.get("min_list_days", 120))
        self.exclude_st = bool(self.p.get("exclude_st", True))
        self.ok: np.ndarray | None = None
        self.amt20: np.ndarray | None = None
        self.filter_masks: list[tuple[str, np.ndarray]] = []
        self._name_map: dict | None = None

    # ------------------------------------------------------------ 股票池过滤
    def prepare(self) -> None:
        if self.ok is not None:
            return
        md = self.md
        if self.amt20 is None:
            self.amt20 = _rolling_mean(md.amount, 20)
        # 上市天数按每个交易日计算
        first_valid = np.argmax(~np.isnan(md.close), axis=0)
        day_idx = np.arange(md.n_dates)[:, None]
        listed_days = np.where(np.isnan(md.close).all(axis=0)[None, :], 0, day_idx - first_valid[None, :])
        self.listed_days = listed_days

        # 逐条过滤条件单独保留，既用于合成 ok，也用于界面展示漏斗
        self.filter_masks: list[tuple[str, np.ndarray]] = [
            ("当日有行情", md.valid),
            ("已上市且在存续期", md.list_ok),
            (f"上市满 {self.min_list_days} 个交易日", listed_days >= self.min_list_days),
            (f"20 日均成交额 ≥ {self.min_amt/1e4:.0f} 万元",
             np.nan_to_num(self.amt20, nan=0.0) >= self.min_amt),
            (f"真实价格 ≥ {self.min_price:.2f} 元",
             np.nan_to_num(md.close / np.where(md.adj > 0, md.adj, 1.0)) >= self.min_price),
        ]
        if self.exclude_st and md.st_mask is not None:
            self.filter_masks.append(("剔除风险警示(ST/*ST)", ~md.st_mask))
        pool = self.p.get("pool_codes")
        if pool:
            mask = np.zeros(md.n_codes, dtype=bool)
            idx = {c: i for i, c in enumerate(md.codes)}
            for code in pool:
                j = idx.get(str(code).zfill(6))
                if j is not None:
                    mask[j] = True
            full = np.broadcast_to(mask[None, :], (md.n_dates, md.n_codes))
            self.filter_masks.append((f"限定股票池（{len(pool)} 只）", full))

        ok = np.ones((md.n_dates, md.n_codes), dtype=bool)
        for _, m in self.filter_masks:
            ok &= m
        self.ok = ok

    # ------------------------------------------------------------ 打分
    def score(self, i: int) -> np.ndarray:
        raise NotImplementedError

    def score_detail(self, i: int, c: int) -> dict:
        """单只股票的打分明细，供界面解释"为什么是它"。"""
        return {"score": float(self.score(i)[c])}

    def select(self, i: int) -> dict[int, float]:
        self.prepare()
        if i < 1:
            return {}
        ok = self.ok[i]
        if not ok.any():
            return {}
        s = self.score(i)
        s = np.where(ok, s, -np.inf)
        finite = np.isfinite(s)
        if not finite.any():
            return {}
        idx = np.flatnonzero(finite)
        if len(idx) <= self.hold_num:
            chosen = idx
        else:
            part = np.argpartition(-s[idx], self.hold_num)[: self.hold_num]
            chosen = idx[part]
        w = min(1.0 / max(len(chosen), 1), self.max_weight)
        return {int(c): float(w) for c in chosen}

    # ------------------------------------------------------------ 解释
    def explain(self, i: int, top_n: int = 30) -> dict:
        """生成一个调仓日的选股留痕：漏斗、候选评分、入选名单与原因。"""
        self.prepare()
        md = self.md
        date = str(np.datetime_as_string(md.dates[i], unit="D"))
        funnel = []
        remain = np.ones(md.n_codes, dtype=bool)
        funnel.append({"step": "全部标的", "remain": int(md.n_codes), "removed": 0})
        for name, m in self.filter_masks:
            cur = m[i]
            removed = int((remain & ~cur).sum())
            remain = remain & cur
            funnel.append({"step": name, "remain": int(remain.sum()), "removed": removed})

        s = self.score(i)
        scored = np.where(remain, s, np.nan)
        finite = np.isfinite(scored)
        chosen_map = self.select(i)
        chosen = list(chosen_map.keys())

        cands = []
        if finite.any():
            idx = np.flatnonzero(finite)
            order = idx[np.argsort(-scored[idx])]
            for rank, c in enumerate(order[:top_n], 1):
                code = md.codes[c]
                detail = self.score_detail(i, int(c))
                cands.append({
                    "rank": rank, "code": code,
                    "name": self._name(code),
                    "score": round(float(scored[c]), 6),
                    "chosen": bool(c in chosen_map),
                    "weight": round(chosen_map.get(int(c), 0.0), 4),
                    **{k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in detail.items() if k != "score"},
                })

        chosen_rows = []
        for c in chosen:
            code = md.codes[c]
            detail = self.score_detail(i, int(c))
            chosen_rows.append({
                "code": code, "name": self._name(code),
                "score": round(float(scored[c]), 6),
                "weight": round(chosen_map[c], 4),
                "rank": next((r["rank"] for r in cands if r["code"] == code), None),
                **{k: (round(v, 4) if isinstance(v, float) else v)
                   for k, v in detail.items() if k != "score"},
            })
        chosen_rows.sort(key=lambda r: -r["score"])

        scores_valid = scored[finite]
        return {
            "date": date,
            "strategy": self.name,
            "params": {k: v for k, v in self.p.items() if k != "pool_codes"},
            "universe": int(md.n_codes),
            "funnel": funnel,
            "eligible": int(remain.sum()),
            "scored": int(finite.sum()),
            "hold_num": int(self.hold_num),
            "max_weight": float(self.max_weight),
            "cutoff_score": (round(float(scores_valid.min()), 6) if chosen_rows else None),
            "chosen": chosen_rows,
            "candidates": cands,
            "note": ("入选规则：在通过全部过滤条件且有因子值的标的中，按得分从高到低取 "
                     f"{self.hold_num} 只，等权配置且单票不超过 {self.max_weight:.0%}。"
                     if chosen_rows else "本日无标的入选（过滤后为空或因子无值）。"),
        }

    def _name(self, code: str) -> str:
        if self._name_map is None:
            dim = self.md.stock_dim
            self._name_map = dict(zip(dim["code"], dim["name"])) if not dim.empty else {}
        return self._name_map.get(code, "")


class BuyHold(Strategy):
    name = "买入持有"
    desc = "首次调仓等权买入并长期持有，作为基准对照组"

    def score(self, i: int) -> np.ndarray:
        return np.zeros(self.md.n_codes, dtype=np.float32)

    def score_detail(self, i: int, c: int) -> dict:
        return {"score": 0.0, "依据": "不做排序，等权买入"}


class Momentum(Strategy):
    name = "动量轮动"
    desc = "过去 N 日涨幅排名靠前的股票等权持有，按月/周轮动"

    def __init__(self, md, params=None):
        super().__init__(md, params)
        self.lookback = int(self.p.get("lookback", 60))
        self.skip = int(self.p.get("skip", 0))
        self._cache: np.ndarray | None = None

    def score(self, i: int) -> np.ndarray:
        md = self.md
        j = i - self.lookback
        if j < 0:
            return np.full(md.n_codes, np.nan, dtype=np.float32)
        ref = i - self.skip if self.skip else i
        out = md.close[ref] / md.close[j] - 1.0
        return np.where(np.isfinite(out), out, np.nan)

    def score_detail(self, i: int, c: int) -> dict:
        md = self.md
        j = i - self.lookback
        ref = i - self.skip if self.skip else i
        if j < 0:
            return {"score": float("nan")}
        base, now = float(md.close[j, c]), float(md.close[ref, c])
        return {
            "score": now / base - 1.0 if base else float("nan"),
            "回看天数": self.lookback,
            "起点日": str(np.datetime_as_string(md.dates[j], unit="D")),
            "起点后复权价": round(base, 4),
            "最新后复权价": round(now, 4),
        }


class MaTrend(Strategy):
    name = "趋势跟踪"
    desc = "价格站上长均线且短中期动量为正，按动量排序持仓"

    def __init__(self, md, params=None):
        super().__init__(md, params)
        self.lookback = int(self.p.get("lookback", 60))
        self.ma = int(self.p.get("ma", 120))
        self._ma_cache: np.ndarray | None = None

    def score(self, i: int) -> np.ndarray:
        md = self.md
        if i - self.lookback < 0 or i - self.ma < 0:
            return np.full(md.n_codes, np.nan, dtype=np.float32)
        if self._ma_cache is None:
            self._ma_cache = _rolling_mean(md.close.astype(np.float32), self.ma)
        ma = self._ma_cache[i]
        mom = md.close[i] / md.close[i - self.lookback] - 1.0
        above = md.close[i] > ma
        out = np.where(above & np.isfinite(mom), mom, np.nan)
        return out

    def score_detail(self, i: int, c: int) -> dict:
        md = self.md
        if i - self.lookback < 0 or i - self.ma < 0:
            return {"score": float("nan")}
        if self._ma_cache is None:
            self._ma_cache = _rolling_mean(md.close.astype(np.float32), self.ma)
        ma_v = float(self._ma_cache[i, c])
        base = float(md.close[i - self.lookback, c])
        now = float(md.close[i, c])
        return {
            "score": now / base - 1.0 if base else float("nan"),
            "均线天数": self.ma,
            f"{self.ma}日均线": round(ma_v, 4),
            "收盘后复权价": round(now, 4),
            "是否站上均线": bool(now > ma_v),
        }


class Reversal(Strategy):
    name = "短期反转"
    desc = "过去 N 日跌幅最大的股票等权持有，捕捉超跌反弹"

    def __init__(self, md, params=None):
        super().__init__(md, params)
        self.lookback = int(self.p.get("lookback", 20))

    def score(self, i: int) -> np.ndarray:
        md = self.md
        j = i - self.lookback
        if j < 0:
            return np.full(md.n_codes, np.nan, dtype=np.float32)
        ret = md.close[i] / md.close[j] - 1.0
        return np.where(np.isfinite(ret), -ret, np.nan)

    def score_detail(self, i: int, c: int) -> dict:
        md = self.md
        j = i - self.lookback
        if j < 0:
            return {"score": float("nan")}
        base, now = float(md.close[j, c]), float(md.close[i, c])
        ret = now / base - 1.0 if base else float("nan")
        return {
            "score": -ret,
            "回看天数": self.lookback,
            "区间涨跌幅": round(ret, 4),
            "起点后复权价": round(base, 4),
            "最新后复权价": round(now, 4),
        }


class LowVol(Strategy):
    name = "低波动"
    desc = "过去 N 日日收益波动率最低的股票等权持有"

    def __init__(self, md, params=None):
        super().__init__(md, params)
        self.lookback = int(self.p.get("lookback", 60))

    def score(self, i: int) -> np.ndarray:
        md = self.md
        j = i - self.lookback
        if j < 0:
            return np.full(md.n_codes, np.nan, dtype=np.float32)
        seg = md.close[j: i + 1]
        ret = np.diff(seg, axis=0) / seg[:-1]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vol = np.nanstd(ret, axis=0)
        return np.where(np.isfinite(vol) & (vol > 0), -vol, np.nan)

    def score_detail(self, i: int, c: int) -> dict:
        md = self.md
        j = i - self.lookback
        if j < 0:
            return {"score": float("nan")}
        seg = md.close[j: i + 1, c].astype(float)
        ret = np.diff(seg) / seg[:-1]
        valid = ret[np.isfinite(ret)]
        if valid.size < 2:
            return {"score": float("nan"), "窗口交易日": self.lookback, "样本不足": True}
        vol = float(np.std(valid, ddof=1))
        return {
            "score": -vol,
            "窗口交易日": self.lookback,
            "日波动率": round(vol, 6),
            "年化波动率": round(vol * (244 ** 0.5), 4),
            "样本收益数": int(np.isfinite(ret).sum()),
        }


STRATEGIES = {
    BuyHold.name: BuyHold,
    Momentum.name: Momentum,
    MaTrend.name: MaTrend,
    Reversal.name: Reversal,
    LowVol.name: LowVol,
}

PARAM_SCHEMA = {
    BuyHold.name: [],
    Momentum.name: [
        {"key": "lookback", "label": "动量回看天数", "min": 10, "max": 250, "default": 60, "step": 5},
        {"key": "skip", "label": "跳过最近天数", "min": 0, "max": 20, "default": 0, "step": 1},
    ],
    MaTrend.name: [
        {"key": "lookback", "label": "动量回看天数", "min": 10, "max": 250, "default": 60, "step": 5},
        {"key": "ma", "label": "长均线天数", "min": 20, "max": 250, "default": 120, "step": 10},
    ],
    Reversal.name: [
        {"key": "lookback", "label": "反转回看天数", "min": 5, "max": 60, "default": 20, "step": 1},
    ],
    LowVol.name: [
        {"key": "lookback", "label": "波动率窗口", "min": 20, "max": 250, "default": 60, "step": 10},
    ],
}
