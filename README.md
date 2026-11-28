# 股票回测平台 · 云端版（Python 托管）

本地 A 股量化回测平台的云端部署形态，可直接部署到 **Streamlit Community Cloud**，
或任何支持 Python 的托管（Render / Railway / HF Spaces / 自建服务器）。

## 一键部署（Streamlit Community Cloud）

点下面这个链接，用 GitHub 账号登录后确认即可（配置已预填）：

https://share.streamlit.io/deploy?repository=Fele-Spec/stock-quant-cloud&branch=main&mainModule=app.py

或者手动：https://share.streamlit.io/ → New app → 仓库 `Fele-Spec/stock-quant-cloud`、
分支 `main`、主文件 `app.py` → Deploy。

首次构建约 2-3 分钟；首次访问会自动下载数据包（约 82 MB，25 秒左右），之后秒开。

## 能力

- 回测工作台：改参数、换股票池、重跑回测，看净值/回撤/持仓/交易
- 数据中心：数据规模、质量检查、单股原始/清洗/复权三套行情
- 回测实验室：一次回测拆成 9 步，逐步查看选股、信号、订单、成交、持仓、净值、绩效
- 学习模式：结合真实回测数字讲解每一步公式与常见错误

## 数据

首次启动自动从本仓库 Release 下载 `warehouse_pack.zip`（82 MB）：

| 项目 | 内容 |
| --- | --- |
| 标的 | 沪深300 + 中证500 当前成分 + 北交所市值前 50，共 850 只 |
| 区间 | 2016-01-01 ~ 2026-11-27 |
| 记录 | 1,858,106 条日线（后复权 + 复权因子 + 原始行情子集） |
| 说明 | 云端为**子集**；完整 5,949 只用本机版 |

可用环境变量 `STOCKQUANT_PACK_URL` 指向其它 zip 地址。

## 本地预览

```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py
```

首次运行会下载数据包；也可手动下载 Release 里的 zip 解压到 `data/`。