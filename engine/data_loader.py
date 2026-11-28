"""数据仓访问层：把 Parquet 数据仓装配成回测用的矩阵结构。

上层（策略/撮合）只看到矩阵与语义化接口，不接触文件路径与解析逻辑；
将来换成通达信本地文件或其它数据源，只需替换本文件。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import config


# ---------------------------------------------------------------- 维度表
def load_dim_stock() -> pd.DataFrame:
    p = config.WAREHOUSE_DIR / f"{config.T_DIM_STOCK}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["code", "market", "name", "list_date", "delist_date",
                                     "board", "status", "total_mv", "float_mv", "industry"])
    df = pd.read_parquet(p)
    df["code"] = df["code"].astype(str).str.zfill(6)
    return df


def load_calendar() -> pd.DataFrame:
    p = config.WAREHOUSE_DIR / f"{config.T_DIM_CAL}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["cal_date", "is_open", "prev_trade_date"])
    return pd.read_parquet(p)


def load_st_history() -> pd.DataFrame:
    p = config.WAREHOUSE_DIR / f"{config.T_DIM_ST}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["code", "start_date", "end_date", "st_type"])
    df = pd.read_parquet(p)
    for c in ("start_date", "end_date"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def load_index_members() -> pd.DataFrame:
    p = config.WAREHOUSE_DIR / f"{config.T_DIM_INDEX}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["index_code", "code", "in_date", "out_date"])
    return pd.read_parquet(p)


def load_benchmark(index_code: str = config.DEFAULT_BENCHMARK) -> pd.DataFrame:
    p = config.WAREHOUSE_DIR / f"index_{index_code}.parquet"
    if not p.exists():
        return pd.DataFrame(columns=["trade_date", "close", "index_code"])
    df = pd.read_parquet(p)
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df.sort_values("trade_date")


def warehouse_stats() -> dict:
    """数据仓概览，供界面展示与自检。"""
    ods = config.WAREHOUSE_DIR / config.T_ODS_DAILY
    files = list(ods.rglob("*.parquet"))
    if not files:
        return {"rows": 0, "stocks": 0, "start": None, "end": None, "size_mb": 0}
    con = duckdb.connect()
    glob = str(ods / "**" / "*.parquet").replace("\\", "/")
    q = con.execute(
        f"SELECT count(*) rows, count(DISTINCT code) stocks, min(trade_date) s, max(trade_date) e "
        f"FROM read_parquet('{glob}', hive_partitioning=true)"
    ).fetchone()
    con.close()
    size = sum(f.stat().st_size for f in config.WAREHOUSE_DIR.rglob("*") if f.is_file())
    return {"rows": q[0], "stocks": q[1], "start": str(q[2]), "end": str(q[3]),
            "size_mb": round(size / 1e6, 1)}


# ---------------------------------------------------------------- 行情读取
def read_daily(start: str | date, end: str | date, codes: list[str] | None = None) -> pd.DataFrame:
    """按区间读取日线（后复权价 + 复权因子），DuckDB 直接查 Parquet。"""
    ods = config.WAREHOUSE_DIR / config.T_ODS_DAILY
    glob = str(ods / "**" / "*.parquet").replace("\\", "/")
    con = duckdb.connect()
    try:
        cond = f"trade_date BETWEEN DATE '{start}' AND DATE '{end}'"
        if codes:
            arr = ",".join("'" + c + "'" for c in codes)
            cond += f" AND code IN ({arr})"
        df = con.execute(
            f"SELECT code, trade_date, open, high, low, close, volume, amount, is_suspend "
            f"FROM read_parquet('{glob}', hive_partitioning=true) WHERE {cond} "
            f"ORDER BY code, trade_date"
        ).df()
        adj = con.execute(
            f"SELECT code, trade_date, adj_factor FROM read_parquet('"
            f"{(config.WAREHOUSE_DIR / (config.T_DIM_ADJ + '.parquet')).as_posix()}') "
            f"WHERE trade_date BETWEEN DATE '{start}' AND DATE '{end}'"
            + (f" AND code IN ({arr})" if codes else "")
        ).df()
    finally:
        con.close()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    adj["trade_date"] = pd.to_datetime(adj["trade_date"])
    df = df.merge(adj, on=["code", "trade_date"], how="left")
    df["adj_factor"] = df["adj_factor"].fillna(1.0)
    return df


def stock_history(code: str) -> pd.DataFrame:
    """单只股票全历史（含不复权还原价）。"""
    df = read_daily("1990-01-01", "2100-01-01", [code])
    if df.empty:
        return df
    df["close_raw"] = df["close"] / df["adj_factor"]
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- 矩阵
@dataclass
class MarketData:
    """日期 × 证券 的二维矩阵，回测引擎的唯一取数入口。"""

    dates: np.ndarray                     # datetime64[D]
    codes: list[str]
    open: np.ndarray                      # 后复权
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    amount: np.ndarray
    adj: np.ndarray                       # 复权因子，真实价 = 后复权价 / adj
    valid: np.ndarray                     # 当日是否有行情（False 视为停牌/未上市/已退市）
    board: np.ndarray                     # 板块编码 0主板 1创业板 2科创板 3北交所
    list_ok: np.ndarray                   # 是否已上市
    ratio_up: np.ndarray                  # 涨停幅度
    ratio_dn: np.ndarray                  # 跌停幅度
    no_limit: np.ndarray                  # 新股初期等不设涨跌幅的情形
    stock_dim: pd.DataFrame = field(default_factory=pd.DataFrame)
    st_mask: np.ndarray | None = None

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    @property
    def n_codes(self) -> int:
        return len(self.codes)

    def code_index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.codes)}

    def date_index(self) -> dict[np.datetime64, int]:
        return {d: i for i, d in enumerate(self.dates)}

    def real_price(self, i: int, field: str = "close") -> np.ndarray:
        """第 i 个交易日的真实价格（后复权价 / 复权因子）。"""
        p = getattr(self, field)[i]
        return p / np.where(self.adj[i] > 0, self.adj[i], 1.0)


def _board_code(board: str) -> int:
    return {"主板": 0, "创业板": 1, "科创板": 2, "北交所": 3}.get(str(board), 0)


def build_matrix(start: str, end: str, universe: list[str] | None = None) -> MarketData:
    """装配回测矩阵。universe 为空表示全市场。"""
    df = read_daily(start, end, universe)
    if df.empty:
        raise RuntimeError("数据仓为空，请先运行 etl/build_warehouse.py")
    dim = load_dim_stock().set_index("code")

    dates = np.array(sorted(df["trade_date"].unique()), dtype="datetime64[D]")
    codes = sorted(df["code"].unique())
    di = {d: i for i, d in enumerate(dates)}
    ci = {c: i for i, c in enumerate(codes)}

    nd, nc = len(dates), len(codes)
    f32 = lambda v: np.full((nd, nc), v, dtype=np.float32)  # noqa: E731
    open_ = f32(np.nan)
    high = f32(np.nan)
    low = f32(np.nan)
    close = f32(np.nan)
    volume = f32(np.nan)
    amount = f32(np.nan)
    adj = np.ones((nd, nc), dtype=np.float32)

    d_idx = df["trade_date"].map(di).to_numpy()
    c_idx = df["code"].map(ci).to_numpy()
    open_[d_idx, c_idx] = df["open"].to_numpy(dtype=np.float32)
    high[d_idx, c_idx] = df["high"].to_numpy(dtype=np.float32)
    low[d_idx, c_idx] = df["low"].to_numpy(dtype=np.float32)
    close[d_idx, c_idx] = df["close"].to_numpy(dtype=np.float32)
    volume[d_idx, c_idx] = df["volume"].to_numpy(dtype=np.float32)
    amount[d_idx, c_idx] = df["amount"].to_numpy(dtype=np.float32)
    adj[d_idx, c_idx] = df["adj_factor"].to_numpy(dtype=np.float32)

    valid = ~np.isnan(close)

    # 板块与上市状态
    board = np.array([_board_code(dim.loc[c, "board"]) if c in dim.index else 0 for c in codes])
    list_dates = np.array([
        np.datetime64(dim.loc[c, "list_date"], "D") if c in dim.index and pd.notna(dim.loc[c, "list_date"])
        else np.datetime64("1990-01-01", "D") for c in codes
    ])
    delist_dates = np.array([
        np.datetime64(dim.loc[c, "delist_date"], "D") if c in dim.index and pd.notna(dim.loc[c, "delist_date"])
        else np.datetime64("2100-01-01", "D") for c in codes
    ])
    list_ok = (dates[:, None] >= list_dates[None, :]) & (dates[:, None] <= delist_dates[None, :])

    # 风险警示标记（按区间还原）
    st_flag = np.zeros((nd, nc), dtype=bool)
    st = load_st_history()
    if not st.empty:
        st = st[st["code"].isin(ci)]
        for r in st.itertuples():
            c = ci.get(r.code)
            if c is None:
                continue
            s = np.datetime64(pd.Timestamp(r.start_date).date(), "D")
            e = np.datetime64(pd.Timestamp(r.end_date).date(), "D") if pd.notna(r.end_date) else np.datetime64("2100-01-01", "D")
            st_flag[(dates >= s) & (dates < e), c] = True

    base = np.array([config.LIMIT_MAIN, config.LIMIT_GEM, config.LIMIT_STAR, config.LIMIT_BJ])[board]
    ratio = np.tile(base.astype(np.float32), (nd, 1))
    # 主板风险警示股：2026-07-06 前 5%，之后 10%
    st_cut = np.datetime64(np.datetime64(config.ST_MAIN_RULE_DATE, "D"))
    main_st_old = (board == 0)[None, :] & st_flag & (dates[:, None] < st_cut)
    ratio[main_st_old] = config.LIMIT_ST_MAIN_OLD
    st_flag_eff = st_flag.copy()

    # 新股初期：主板首日 44%，创业板/科创板前 5 日不设限，北交所首日不设限
    days_since_list = (dates[:, None] - list_dates[None, :]).astype("timedelta64[D]").astype(int)
    no_limit = np.zeros((nd, nc), dtype=bool)
    no_limit |= (board == 1)[None, :] & (days_since_list < 5)
    no_limit |= (board == 2)[None, :] & (days_since_list < 5)
    no_limit |= (board == 3)[None, :] & (days_since_list < 1)
    ratio_up = ratio.copy()
    ratio_dn = ratio.copy()
    # 主板新股首日 44% / -36%
    main_new = (board == 0)[None, :] & (days_since_list < 1)
    ratio_up[main_new] = 0.44
    ratio_dn[main_new] = 0.36

    return MarketData(
        dates=dates, codes=list(codes), open=open_, high=high, low=low, close=close,
        volume=volume, amount=amount, adj=adj, valid=valid, board=board, list_ok=list_ok,
        ratio_up=ratio_up, ratio_dn=ratio_dn, no_limit=no_limit,
        stock_dim=dim.reset_index() if not dim.empty else pd.DataFrame(), st_mask=st_flag_eff,
    )


def rebalance_mask(dates: np.ndarray, freq: str) -> np.ndarray:
    """调仓日：每日 / 每周最后一个交易日 / 每月最后一个交易日。"""
    n = len(dates)
    mask = np.ones(n, dtype=bool)
    if freq == "每日":
        return mask
    s = pd.Series(pd.to_datetime(dates))
    if freq == "每周":
        key = s.dt.isocalendar().year.astype(str) + "-" + s.dt.isocalendar().week.astype(str)
    elif freq == "每月":
        key = s.dt.year.astype(str) + "-" + s.dt.month.astype(str)
    elif freq == "每季":
        key = s.dt.year.astype(str) + "-Q" + s.dt.quarter.astype(str)
    else:
        return mask
    last = key != key.shift(-1)
    mask = np.asarray(last.to_numpy(), dtype=bool).copy()
    mask[-1] = False
    return mask
