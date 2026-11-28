# 股票回测平台 · 云端版（Python 托管）

本地 A 股量化回测平台的云端部署形态，可直接部署到 **Streamlit Community Cloud** 或任何
支持 Python 的托管（Render / Railway / HF Spaces / 自建服务器）。

## 能力

- 回测工作台：改参数、换股票池、重跑回测，看净值/回撤/持仓/交易
- 数据中心：数据规模、质量检查、单股原始/清洗/复权三套行情
- 回测实验室：一次回测拆成 9 步，逐步查看选股、信号、订单、成交、持仓、净值、绩效
- 学习模式：结合真实回测数字讲解每一步公式与常见错误

## 数据

首次启动自动从本仓库 Release 下载 `warehouse_pack.zip`（约 82 MB）并解包：

- 标的：沪深300 + 中证500 当前成分 + 北交所市值前 50，共 850 只
- 区间：2016-01-01 ~ 2026-11-27，1,858,106 条日线
- 说明：云端为**子集**；完整 5,949 只用本机版（D:\PythonProject\stock-quant）

可用环境变量 `STOCKQUANT_PACK_URL` 指向其它 zip 地址。

## 部署到 Streamlit Community Cloud

1. 打开 https://share.streamlit.io/ ，用 GitHub 账号登录
2. New app → 选择本仓库 `Fele-Spec/stock-quant-cloud`，分支 `main`，主文件 `app.py`
3. Deploy。首次构建约 2-3 分钟，之后首次访问会下载数据包（约 10-30 秒）

## 部署到 Hugging Face Spaces（可选）

建一个 Streamlit SDK Space，把本仓库内容推上去即可；数据包同样会在首次启动时下载。

## 本地预览

```bash
pip install -r requirements.txt
streamlit run app.py
```

首次运行会下载数据包；也可先手动下载 `warehouse_pack.zip` 解压到 `data/`。