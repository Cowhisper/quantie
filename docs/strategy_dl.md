# 深度学习预测策略（DlPredictStrategy）

用 `dl/` 模块训练好的 Transformer 模型（次日涨跌 7 分类 + 涨跌幅回归）驱动交易。
策略短名 `dl`，与其他策略一样适配回测（`python quantie.py backtest engine.strategies=[dl]`）、
预测（`python quantie.py forecast forecast.strategies=[dl]`）与本地模拟账户。

## 信号逻辑

- **特征**：与训练完全同口径 —— 截至信号日的连续 T 日窗口（T 取自 ckpt 的
  `seq_len`，默认 30），价格/交易量/换手率按窗口 min-max 归一化到 [-1, 1]，
  time_norm ∈ [-1, 1]，行业走 `dl/data/meta.json` 的 Embedding 词表。
  每只股票的全部窗口一次性批量过模型（`sliding_window_view` 向量化）。
- **买入**：模型预测次日标签 ∈ {涨, 大涨, 近乎涨停} 且看涨概率
  （P涨+P大涨+P近乎涨停）≥ `min_bull_prob`（默认 0.5）。信号日收盘确认，
  **次日开盘买入**（无前视偏差，与示例策略同口径）。
- **卖出**：持仓期间每日收盘用最新预测判断次日——预测转
  {跌, 大跌, 近乎跌停} 次日开盘卖出；或持有满 `hold_days`（默认 5）个交易日
  时间退出；区间结束/数据末尾按收盘强制平仓。卖出全仓。
- **评分**：`Trade.score` = 看涨概率，账户层（lib/account.py）在资金/持仓
  约束下按评分降序配给成交。

## 参数（configs/quantie.yaml 的 DlPredictStrategy 段）

| 参数 | 默认 | 说明 |
|---|---|---|
| ckpt | dl/checkpoints/best.pt | 模型 checkpoint（dl/train.py 保存） |
| data_dir | dl/data | 预处理数据目录（取 meta.json 行业词表） |
| min_bull_prob | 0.5 | 看涨概率下限（0~1） |
| hold_days | 5 | 最长持有交易日数 |
| batch_size | 1024 | 模型批量推理的 batch 大小 |

## 注意

- 回测全市场会比规则策略慢（每只股票一次模型批量推理，MPS 上全市场约数分钟）。
- 策略效果取决于 dl/ 模型的训练质量；`dl/vis.py` 页面可结合混淆矩阵检查
  模型在目标区间（如预测=涨、GT=跌 的错误样本）上的表现后再定参数。
- forecast 路径会复用策略 run()（含合成次日 K 线），与回测产出同一套信号。
