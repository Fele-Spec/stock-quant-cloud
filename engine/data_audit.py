"""数据仓审计与查询（数据中心后端）。

所有函数只做真实查询：DuckDB 直读 Parquet / 读维度文件，
不生成任何模拟数据；尚未接入的表（如停复牌独立表）明确标注为「未接入」。
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import config
from engine import trace as tr


def _con() -> duckdb.DuckDBPyConnection:
    return duckdb.connect()


def ods_glob() -> str:
    return str(config.WAREHOUSE_DIR / config.T_ODS_DAILY / "**" / "*.parquet").replace("\\", "/")


def _p(name: str) -> str:
    return (config.WAREHOUSE_DIR / f"{name}.parquet").as_posix()


# ---------------------------------------------------------------- 概览
def overview() -> dict:
    con = _con()
    try:
        row = con.execute(
            f"SELECT count(*) rows, count(DISTINCT code) codes, min(trade_date) s, max(trade_date) e "
            f"FROM read_parquet('{ods_glob()}', hive_partitioning=true)").fetchone()
        years = con.execute(
            f"SELECT count(DISTINCT year) FROM read_parquet('{ods_glob()}', hive_partitioning=true)"
        ).fetchone()[0]
    finally:
        con.close()
    size = sum(f.stat().st_size for f in config.WAREHOUSE_DIR.rglob("*") if f.is_file())
    raw_size = sum(f.stat().st_size for f in config.RAW_DIR.rglob("*") if f.is_file())
    build = {}
    p = config.META_DIR / "build_info.json"
    if p.exists():
        build = json.loads(p.read_text(encoding="utf-8"))
    updates = sorted(config.META_DIR.glob("update_*.json"))
    last_update = {}
    if updates:
        try:
            last_update = json.loads(updates[-1].read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            last_update = {}
    return {
        "rows": int(row[0]), "codes": int(row[1]),
        "start": str(row[2]), "end": str(row[3]),
        "years": int(years),
        "warehouse_mb": round(size / 1e6, 1),
        "raw_mb": round(raw_size / 1e6, 1),
        "raw_files": len(list((config.RAW_EM_DIR / "kline").glob("*.parquet"))),
        "data_version": tr.data_version(),
        "engine_version": tr.ENGINE_VERSION,
        "built_at": build.get("built_at", ""),
        "build_source": build.get("source", ""),
        "built_rows": build.get("rows"),
        "last_update": last_update,
        "update_count": len(updates),
    }


def _market_label(row) -> str:
    if str(row.get("board")) == "北交所":
        return "北交所"
    return {"sh": "沪市", "sz": "深市"}.get(str(row.get("market")), str(row.get("market")))


def board_counts() -> pd.DataFrame:
    dim = pd.read_parquet(_p(config.T_DIM_STOCK))
    dim["board"] = dim["board"].fillna("主板")
    dim["市场"] = dim.apply(_market_label, axis=1)
    out = (dim.groupby(["市场", "board"]).size().reset_index(name="数量")
           .sort_values(["市场", "数量"], ascending=[True, False]))
    return out.rename(columns={"market": "市场"})


def status_counts() -> pd.DataFrame:
    dim = pd.read_parquet(_p(config.T_DIM_STOCK))
    dim["status"] = dim["status"].fillna("正常")
    out = dim.groupby("status").size().reset_index(name="数量")
    names = {"正常": "上市交易", "停牌": "停牌", "退市": "已退市"}
    out["status"] = out["status"].map(lambda s: names.get(s, s))
    return out


def market_totals() -> pd.DataFrame:
    dim = pd.read_parquet(_p(config.T_DIM_STOCK))
    dim["board"] = dim["board"].fillna("主板")
    dim["市场"] = dim.apply(_market_label, axis=1)
    out = dim.groupby("市场").size().reset_index(name="数量")
    return out


# ---------------------------------------------------------------- 质量检查
def dup_check() -> dict:
    con = _con()
    try:
        n = con.execute(
            f"SELECT count(*) FROM (SELECT code, trade_date, count(*) c FROM "
            f"read_parquet('{ods_glob()}', hive_partitioning=true) GROUP BY 1,2 HAVING c>1)"
        ).fetchone()[0]
        sample = con.execute(
            f"SELECT code, trade_date, count(*) c FROM read_parquet('{ods_glob()}', hive_partitioning=true) "
            f"GROUP BY 1,2 HAVING c>1 ORDER BY c DESC LIMIT 20").df()
    finally:
        con.close()
    return {"count": int(n), "sample": sample}


def missing_check() -> dict:
    """以交易日历为准，统计每只股票在上市区间内缺失的交易日。"""
    con = _con()
    try:
        per = con.execute(
            f"SELECT code, min(trade_date) s, max(trade_date) e, count(*) n "
            f"FROM read_parquet('{ods_glob()}', hive_partitioning=true) GROUP BY code"
        ).df()
    finally:
        con.close()
    cal = pd.read_parquet(_p(config.T_DIM_CAL))
    cal["cal_date"] = pd.to_datetime(cal["cal_date"])
    open_days = np.sort(cal.loc[cal["is_open"], "cal_date"].to_numpy())
    s = pd.to_datetime(per["s"]).to_numpy()
    e = pd.to_datetime(per["e"]).to_numpy()
    i0 = np.searchsorted(open_days, s, side="left")
    i1 = np.searchsorted(open_days, e, side="right")
    per["expected"] = i1 - i0
    per["gap"] = per["expected"] - per["n"]
    bad = per[per["gap"] > 0].sort_values("gap", ascending=False)
    big = bad[bad["gap"] > 100]
    return {
        "stocks_with_gap": int(len(bad)),
        "total_gap_days": int(bad["gap"].sum()) if len(bad) else 0,
        "big_gap_stocks": int(len(big)),
        "big_gap_days": int(big["gap"].sum()) if len(big) else 0,
        "sample": bad.head(30)[["code", "s", "e", "n", "expected", "gap"]],
        "checked_stocks": int(len(per)),
        "note": ("缺口 = 交易日历中该股票存续期内、但在数据仓里没有行的交易日，"
                 "既包含停牌日（平台以缺行表示停牌，撮合时委托顺延），也包含数据源未提供的日期。"),
    }


def price_anomaly(limit: int = 20) -> dict:
    con = _con()
    try:
        n = con.execute(
            f"""SELECT count(*) FROM read_parquet('{ods_glob()}', hive_partitioning=true)
                WHERE high < low OR open <= 0 OR close <= 0 OR high <= 0 OR low <= 0
                   OR open > high*1.001 OR open < low*0.999
                   OR close > high*1.001 OR close < low*0.999"""
        ).fetchone()[0]
        sample = con.execute(
            f"""SELECT code, trade_date, open, high, low, close FROM
                read_parquet('{ods_glob()}', hive_partitioning=true)
                WHERE high < low OR open <= 0 OR close <= 0 OR high <= 0 OR low <= 0
                   OR open > high*1.001 OR open < low*0.999
                   OR close > high*1.001 OR close < low*0.999
                ORDER BY trade_date DESC LIMIT {int(limit)}"""
        ).df()
    finally:
        con.close()
    return {"count": int(n), "sample": sample}


def volume_anomaly(days: int = 60, limit: int = 20) -> dict:
    """成交额/成交量得到的均价应落在当日真实价区间内（用近 N 日控制扫描量）。"""
    con = _con()
    adj = _p(config.T_DIM_ADJ)
    try:
        base = (f"FROM read_parquet('{ods_glob()}', hive_partitioning=true) d "
                f"JOIN read_parquet('{adj}') a USING (code, trade_date) "
                f"WHERE d.trade_date >= (SELECT max(trade_date) - INTERVAL {int(days)} DAY "
                f"FROM read_parquet('{ods_glob()}', hive_partitioning=true)) AND d.volume > 0")
        n = con.execute(
            f"""SELECT count(*) {base}
                AND (d.amount / d.volume < (d.low / a.adj_factor) * 0.9
                  OR d.amount / d.volume > (d.high / a.adj_factor) * 1.1)""").fetchone()[0]
        zero_vol = con.execute(
            f"""SELECT count(*) FROM read_parquet('{ods_glob()}', hive_partitioning=true)
                WHERE volume <= 0 AND amount > 0
                AND trade_date >= (SELECT max(trade_date) - INTERVAL {int(days)} DAY
                FROM read_parquet('{ods_glob()}', hive_partitioning=true))""").fetchone()[0]
        sample = con.execute(
            f"""SELECT d.code, d.trade_date, d.volume, d.amount, d.high, d.low,
                       d.amount / d.volume AS vwap, a.adj_factor
                {base}
                AND (d.amount / d.volume < (d.low / a.adj_factor) * 0.9
                  OR d.amount / d.volume > (d.high / a.adj_factor) * 1.1)
                ORDER BY d.trade_date DESC LIMIT {int(limit)}""").df()
    finally:
        con.close()
    return {"count": int(n), "zero_volume": int(zero_vol), "days": days, "sample": sample}


def adj_summary() -> dict:
    con = _con()
    try:
        row = con.execute(
            f"SELECT count(*), count(DISTINCT code), min(adj_factor), max(adj_factor) "
            f"FROM read_parquet('{_p(config.T_DIM_ADJ)}')").fetchone()
        big = con.execute(
            f"SELECT count(*) FROM read_parquet('{_p(config.T_DIM_DIVIDEND)}') "
            f"WHERE adj_ratio > 1.5").fetchone()[0]
    finally:
        con.close()
    return {"rows": int(row[0]), "codes": int(row[1]),
            "min": round(float(row[2]), 6), "max": round(float(row[3]), 4),
            "big_events": int(big)}


def dividend_summary() -> dict:
    p = config.WAREHOUSE_DIR / f"{config.T_DIM_DIVIDEND}.parquet"
    if not p.exists():
        return {"available": False}
    df = pd.read_parquet(p)
    df["ex_date"] = pd.to_datetime(df["ex_date"])
    recent = df.sort_values("ex_date", ascending=False).head(30)
    return {"available": True, "events": int(len(df)), "codes": int(df["code"].nunique()),
            "start": str(df["ex_date"].min().date()), "end": str(df["ex_date"].max().date()),
            "recent": recent}


def suspend_summary() -> dict:
    p = config.WAREHOUSE_DIR / f"{config.T_DIM_SUSPEND}.parquet"
    if not p.exists():
        return {"available": False,
                "note": "停复牌独立表（dim_suspend）未接入；平台以「当日无行情」隐式判定停牌，"
                        "撮合时委托自动顺延至复牌日。"}
    df = pd.read_parquet(p)
    return {"available": True, "rows": len(df), "codes": df["code"].nunique()}


def st_summary() -> dict:
    p = config.WAREHOUSE_DIR / f"{config.T_DIM_ST}.parquet"
    if not p.exists():
        return {"available": False}
    df = pd.read_parquet(p)
    return {"available": True, "count": int(len(df)),
            "note": "仅当前风险警示快照；历史 ST 区间尚未接入，回测中 ST 剔除以该快照为准。"}


def index_summary() -> pd.DataFrame:
    p = config.WAREHOUSE_DIR / f"{config.T_DIM_INDEX}.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    return (df.groupby("index_code").size().reset_index(name="成分数量")
            .rename(columns={"index_code": "指数代码"}))


# ---------------------------------------------------------------- 个股明细
def stock_options() -> pd.DataFrame:
    dim = pd.read_parquet(_p(config.T_DIM_STOCK))
    dim["code"] = dim["code"].astype(str).str.zfill(6)
    return dim[["code", "name", "board", "status", "market"]].sort_values("code").reset_index(drop=True)


RAW_SOURCE = {"kind": "原始文件"}


def raw_history(code: str) -> pd.DataFrame:
    """原始（不复权）行情。

    优先级：本机逐只原始文件 → 云端数据包里的 raw_subset → 由后复权价与因子还原。
    RAW_SOURCE["kind"] 会记录本次实际来源，供界面如实标注。
    """
    p = config.RAW_EM_DIR / "kline" / f"{code}.parquet"
    if p.exists():
        df = pd.read_parquet(p)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        RAW_SOURCE["kind"] = "原始文件（data/raw/em/kline）"
        return df.sort_values("trade_date").reset_index(drop=True)

    sub = config.WAREHOUSE_DIR / "raw_subset.parquet"
    if sub.exists():
        con = _con()
        try:
            df = con.execute(
                "SELECT trade_date, code, open_raw, high_raw, low_raw, close_raw, volume, amount "
                "FROM read_parquet(?) WHERE code = ? ORDER BY trade_date",
                [sub.as_posix(), code]).df()
        finally:
            con.close()
        if len(df):
            df["trade_date"] = pd.to_datetime(df["trade_date"])
            RAW_SOURCE["kind"] = "原始文件（云端数据包子集）"
            return df.reset_index(drop=True)

    clean = clean_history(code)
    if clean.empty:
        return pd.DataFrame()
    adj = clean["adj_factor"].replace(0, np.nan)
    df = pd.DataFrame({
        "trade_date": clean["trade_date"],
        "code": code,
        "open_raw": clean["open"] / adj,
        "high_raw": clean["high"] / adj,
        "low_raw": clean["low"] / adj,
        "close_raw": clean["close"] / adj,
        "volume": clean["volume"],
        "amount": clean["amount"],
    })
    RAW_SOURCE["kind"] = "由后复权价 ÷ 复权因子还原（该股未随包提供原始文件）"
    return df.reset_index(drop=True)


def clean_history(code: str) -> pd.DataFrame:
    con = _con()
    try:
        df = con.execute(
            f"SELECT code, trade_date, open, high, low, close, volume, amount, is_suspend "
            f"FROM read_parquet('{ods_glob()}', hive_partitioning=true) WHERE code = ? "
            f"ORDER BY trade_date", [code]).df()
        adj = con.execute(
            f"SELECT trade_date, adj_factor FROM read_parquet('{_p(config.T_DIM_ADJ)}') "
            f"WHERE code = ? ORDER BY trade_date", [code]).df()
    finally:
        con.close()
    if df.empty:
        return df
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    adj["trade_date"] = pd.to_datetime(adj["trade_date"])
    return df.merge(adj, on="trade_date", how="left")


def dividend_events(code: str) -> pd.DataFrame:
    p = config.WAREHOUSE_DIR / f"{config.T_DIM_DIVIDEND}.parquet"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df = df[df["code"] == code]
    if df.empty:
        return df
    df["ex_date"] = pd.to_datetime(df["ex_date"])
    return df.sort_values("ex_date")


def stock_snapshot(code: str, day: str, window: int = 5) -> dict:
    """某只股票某交易日的前后窗口：原始 / 清洗 / 复权 三套数据。"""
    raw = raw_history(code)
    clean = clean_history(code)
    d = pd.Timestamp(day)
    out = {"raw": pd.DataFrame(), "clean": pd.DataFrame(), "sql": {}, "exists": {}}
    if not raw.empty:
        m = (raw["trade_date"] - d).abs() <= pd.Timedelta(days=window * 3)
        out["raw"] = raw[m].copy()
    if not clean.empty:
        m = (clean["trade_date"] - d).abs() <= pd.Timedelta(days=window * 3)
        c = clean[m].copy()
        c["close_raw"] = c["close"] / c["adj_factor"].replace(0, np.nan)
        out["clean"] = c
        out["exists"]["date"] = bool((clean["trade_date"] == d).any())
    out["div"] = dividend_events(code)
    out["sql"]["raw"] = f"read_parquet('data/raw/em/kline/{code}.parquet')"
    out["sql"]["clean"] = (
        f"SELECT * FROM read_parquet('data/warehouse/ods_daily/**/*.parquet') WHERE code='{code}'")
    out["sql"]["adj"] = (
        f"SELECT trade_date, adj_factor FROM read_parquet('data/warehouse/dim_adj_factor.parquet') "
        f"WHERE code='{code}'")
    return out


def sample_rows(code: str, day: str) -> dict:
    """精确某日三条记录：原始、数据仓、复权因子。"""
    out = {}
    r = raw_history(code)
    if not r.empty:
        x = r[r["trade_date"] == pd.Timestamp(day)]
        out["raw"] = x.iloc[0].to_dict() if len(x) else None
    c = clean_history(code)
    if not c.empty:
        x = c[c["trade_date"] == pd.Timestamp(day)]
        out["clean"] = x.iloc[0].to_dict() if len(x) else None
    return out
