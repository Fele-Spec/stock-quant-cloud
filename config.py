"""股票回测平台 - 全局配置.

平台不依赖 DSH 或任何智能体运行时，只用本机 Python 虚拟环境
(.venv) 与 Windows 自带能力运行。
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# 是否运行在云端（Linux 托管 / 显式设置 STOCKQUANT_CLOUD=1）
IS_CLOUD = (os.environ.get("STOCKQUANT_CLOUD") == "1") or (os.name != "nt")


DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_EM_DIR = RAW_DIR / "em"          # 东方财富原始落盘（只增不改）
RAW_TDX_DIR = RAW_DIR / "tdx"        # 通达信 vipdoc 副本（若已装客户端）
WAREHOUSE_DIR = DATA_DIR / "warehouse"
META_DIR = DATA_DIR / "meta"
OUTPUT_DIR = ROOT / "output"
LOG_DIR = ROOT / "logs"

for _d in (DATA_DIR, RAW_DIR, RAW_EM_DIR, RAW_TDX_DIR, WAREHOUSE_DIR, META_DIR, OUTPUT_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 数据仓表
T_DIM_STOCK = "dim_stock"
T_ODS_DAILY = "ods_daily"
T_DIM_ADJ = "dim_adj_factor"
T_DIM_CAL = "dim_trade_calendar"
T_DIM_INDEX = "dim_index_member"
T_DIM_SUSPEND = "dim_suspend"
T_DIM_DIVIDEND = "dim_dividend"
T_DIM_ST = "dim_st_history"

# ---------------------------------------------------------------- 交易规则
# 涨跌幅限制（按板块 + 是否风险警示 + 生效日期共同决定）
LIMIT_MAIN = 0.10
LIMIT_GEM = 0.20        # 创业板 300/301
LIMIT_STAR = 0.20       # 科创板 688/689
LIMIT_BJ = 0.30         # 北交所
LIMIT_ST_MAIN_OLD = 0.05
ST_MAIN_RULE_DATE = "2026-07-06"   # 主板风险警示股由 5% 上调至 10%

# 交易成本（单边）
COMMISSION_RATE = 0.0003          # 佣金 万三
COMMISSION_MIN = 5.0              # 单笔最低 5 元
STAMP_TAX_RATE = 0.0005           # 印花税 万五，仅卖出
TRANSFER_FEE_RATE = 0.00001       # 过户费 十万分之一，双向
SLIPPAGE = 0.001                  # 滑点 千分之一（单边）

# 无风险利率（夏普比率用）
RISK_FREE_RATE = 0.02
TRADING_DAYS_PER_YEAR = 244

# 回测默认参数
DEFAULT_START = "2016-01-01"
DEFAULT_END = "2026-11-27"
DEFAULT_HOLD_NUM = 20
DEFAULT_MAX_WEIGHT = 0.10
DEFAULT_BENCHMARK = "000300"
DEFAULT_CASH = 1_000_000.0
WARMUP_DAYS = 400          # 回测起点前多取的日历天数，供动量/均线预热

# 平台访问端口（本机浏览器）
WEB_PORT = int(os.environ.get("STOCKQUANT_PORT", "8501"))
WEB_HOST = "127.0.0.1"
