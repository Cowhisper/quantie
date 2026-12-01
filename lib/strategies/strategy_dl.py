"""深度学习预测策略：dl/ Transformer 模型预测次日涨跌驱动交易（说明文档见 docs/strategy_dl.md）。

与训练完全同一套特征口径：按 dl/data.py 的 min-max 归一化把每只股票的全部
T 日窗口向量化（sliding_window_view），一次性批量过模型，得到每个信号日的
次日分类预测与预测涨跌幅。

交易规则（信号统一收盘确认、次日开盘成交，避免前视偏差）：
- 买入：模型预测次日为涨 / 大涨 / 近乎涨停，且看涨概率 (P涨+P大涨+P近乎涨停)
  不低于 min_bull_prob，次日开盘买入，评分 = 看涨概率
- 卖出：持仓期间模型预测转跌（跌 / 大跌 / 近乎跌停）次日开盘卖出；
  或持有满 hold_days 个交易日；回测区间结束 / 数据末尾强制平仓
- 卖出全仓；买入量按固定本金仓位计算；买入信号受 conditions 市场过滤约束
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from yacrs import register

from lib.conditions.base import BaseCondition
from lib.conditions.date_range import DateRangeCondition
from lib.position import BasePosition, FixedCapitalPosition
from lib.trade import Trade

from .base import BaseStrategy

# 分类标签 0..6: 近乎跌停/大跌/跌/波动/涨/大涨/近乎涨停
_BULL_CLASSES = (4, 5, 6)
_BEAR_CLASSES = (0, 1, 2)

_MODEL_CACHE: Dict[str, dict] = {}


def _load_model(ckpt: str, data_dir: str) -> dict:
    """惰性加载模型 / seq_len / 行业词表（模块级缓存，同进程只加载一次）"""
    key = f"{ckpt}|{data_dir}"
    if key not in _MODEL_CACHE:
        import json
        import os

        from dl.net import load_model

        device = ("cuda" if torch.cuda.is_available()
                  else "mps" if torch.backends.mps.is_available() else "cpu")
        model, ckpt_state = load_model(ckpt, device)
        seq_len = ckpt_state["config"]["seq_len"]
        sector2id: Dict[str, int] = {}
        meta_path = os.path.join(data_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                sector2id = json.load(f)["sector2id"]
        _MODEL_CACHE[key] = {
            "model": model, "device": device, "seq_len": seq_len,
            "sector2id": sector2id,
            "unknown_id": sector2id.get("-", 0),
            "n_sectors": model.sector_emb.num_embeddings,
        }
    return _MODEL_CACHE[key]


def _windows(x: np.ndarray, seq_len: int) -> np.ndarray:
    """与 dl/data.py 的 window_features 相同的归一化，向量化到全部窗口

    窗口 m 对应 x[m:m+seq_len]（最后一行 = 信号日），返回 (n-seq_len+1, T, C)
    """
    w = np.lib.stride_tricks.sliding_window_view(x, (seq_len, x.shape[1]))[:, 0]
    price = w[:, :, 1:5]
    p_min = price.min(axis=(1, 2), keepdims=True)
    p_max = price.max(axis=(1, 2), keepdims=True)
    rng = np.where(p_max - p_min > 1e-12, p_max - p_min, 1.0)
    price_n = np.where(p_max - p_min > 1e-12,
                       2.0 * (price - p_min) / rng - 1.0, 0.0)

    def col_norm(k: int) -> np.ndarray:
        v = w[:, :, k]
        v_min, v_max = v.min(axis=1, keepdims=True), v.max(axis=1, keepdims=True)
        r = np.where(v_max - v_min > 1e-12, v_max - v_min, 1.0)
        return np.where(v_max - v_min > 1e-12, 2.0 * (v - v_min) / r - 1.0, 0.0)

    feats = np.concatenate(
        [w[:, :, :1], price_n, col_norm(5)[:, :, None], col_norm(6)[:, :, None]],
        axis=2)
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@register()
class DlPredictStrategy(BaseStrategy):
    """
    深度学习预测策略（docs/strategy_dl.md）：dl/ 模型预测次日为涨侧标签
    （涨/大涨/近乎涨停）且看涨概率达标时次日开盘买入；预测转跌或持有满
    hold_days 卖出；区间结束强制平仓。

    模型输入与训练一致：截至信号日的 T 日窗口，价格/交易量/换手率按窗口
    min-max 归一化到 [-1, 1]（T 与词表取自 ckpt 与 dl/data/meta.json）。

    买入倾向评分 = 看涨概率（P涨+P大涨+P近乎涨停），账户层按评分降序配资金/仓位。
    """

    name = "深度学习预测策略"
    description = ("dl/ Transformer 预测次日涨/大涨/近乎涨停且看涨概率达标时次日开盘买入，"
                   "预测转跌或持有N日卖出")

    BUY_REASONS = {
        "model_bullish": "模型预测次日为涨/大涨/近乎涨停，次日开盘买入",
    }
    SELL_REASONS = {
        "model_bearish": "模型预测转跌（跌/大跌/近乎跌停），次日开盘卖出",
        "hold_days": "持有满N个交易日，时间退出",
        "end_of_backtest": "回测区间结束，强制平仓",
    }

    def __init__(self, ckpt: str = "dl/checkpoints/best.pt",
                 data_dir: str = "dl/data",
                 min_bull_prob: float = 0.5,
                 hold_days: int = 5,
                 batch_size: int = 1024,
                 conditions: Optional[List[BaseCondition]] = None,
                 position: Optional[BasePosition] = None) -> None:
        super().__init__()
        self.ckpt = ckpt
        self.data_dir = data_dir
        # CLI key=value 覆盖进来的值是字符串，统一转换
        self.min_bull_prob = float(min_bull_prob)
        self.hold_days = int(hold_days)
        self.batch_size = int(batch_size)
        self.conditions = list(conditions) if conditions else []
        self.position = position if position is not None else FixedCapitalPosition()

    def _predict(self, df_real: pd.DataFrame, sector_id: int) -> dict:
        """对全部真实K线批量推理；返回按 信号日(真实行下标 k) 索引的预测"""
        n = len(df_real)
        day_of_year = df_real["date"].dt.dayofyear.to_numpy()
        time_norm = np.clip((day_of_year - 1) / 365.0 * 2.0 - 1.0, -1.0, 1.0)
        x = np.column_stack([
            time_norm,
            df_real["open"].to_numpy(), df_real["high"].to_numpy(),
            df_real["low"].to_numpy(), df_real["close"].to_numpy(),
            df_real["volume"].to_numpy(), df_real["turn"].to_numpy(),
        ]).astype(np.float32)

        m = _load_model(self.ckpt, self.data_dir)
        seq_len, model, device = m["seq_len"], m["model"], m["device"]
        if n < seq_len:
            return {"seq_len": seq_len, "pred_cls": np.zeros(0, np.int64),
                    "bull_prob": np.zeros(0), "pred_ret": np.zeros(0)}

        feats = _windows(x, seq_len)                    # (M, T, C)
        sec = np.full((len(feats), seq_len), sector_id, np.int64)
        probs = np.empty((len(feats), 7), np.float32)
        regs = np.empty(len(feats), np.float32)
        with torch.no_grad():
            for i in range(0, len(feats), self.batch_size):
                xb = torch.from_numpy(feats[i:i + self.batch_size]).to(device)
                sb = torch.from_numpy(sec[i:i + self.batch_size]).to(device)
                logits, reg = model(xb, sb)
                probs[i:i + self.batch_size] = (torch.softmax(logits, dim=-1)
                                                .cpu().numpy())
                regs[i:i + self.batch_size] = reg.cpu().numpy()
        # 窗口 m 的信号日下标 k = seq_len-1+m
        return {
            "seq_len": seq_len,
            "pred_cls": probs.argmax(axis=1).astype(np.int64),
            "bull_prob": probs[:, list(_BULL_CLASSES)].sum(axis=1),
            "pred_ret": regs * 0.2,  # 归一化回归输出换算回升跌幅
        }

    def run(self, df: pd.DataFrame, start_time, end_time) -> List[Trade]:
        end_ts = pd.Timestamp(end_time)

        df = df.sort_values("date").reset_index(drop=True)
        if df.empty:
            return []

        m = _load_model(self.ckpt, self.data_dir)
        sector = df["sector"].iloc[-1] if "sector" in df.columns else "-"
        sector_id = m["sector2id"].get(sector, m["unknown_id"])
        sector_id = min(sector_id, m["n_sectors"] - 1)

        # 真实K线（forecast 会在末尾追加一根合成K线：open=信号日收盘、其余 NaN，
        # 仅作为买入日成交行，不参与特征计算）
        real_pos = np.flatnonzero(df["close"].notna().to_numpy())
        real_map = {int(p): k for k, p in enumerate(real_pos)}
        df_real = df.iloc[real_pos]
        pred = self._predict(df_real, sector_id)
        seq_len = pred["seq_len"]
        pred_cls, bull_prob = pred["pred_cls"], pred["bull_prob"]

        dates = df["date"]
        open_ = df["open"]
        close = df["close"]

        # 最低买入要求：日期区间 + 全部附加条件取交集（与示例策略同口径）
        conditions = [DateRangeCondition(start_time, end_time), *self.conditions]
        signal_dates = set(df_real["date"])
        for cond in conditions:
            signal_dates &= set(cond(df_real)["date"])

        ticker = df["ticker"].iloc[0]
        name = df["name"].iloc[0] if "name" in df.columns else ticker

        trades: List[Trade] = []
        position_open = False
        entry_pos = -1

        for j in range(len(df)):
            date = dates.iloc[j]
            if not position_open:
                k = real_map.get(j)
                # 信号日需有完整窗口且次日有K线可成交
                if (k is None or k < seq_len - 1 or j + 1 >= len(df)
                        or int(pred_cls[k - (seq_len - 1)]) not in _BULL_CLASSES
                        or bull_prob[k - (seq_len - 1)] < self.min_bull_prob
                        or df_real["date"].iloc[k] not in signal_dates):
                    continue
                entry_pos = j + 1
                entry_date = dates.iloc[entry_pos]
                next_open = open_.iloc[entry_pos]
                if entry_date > end_ts or pd.isna(next_open):
                    continue
                entry_price = float(next_open)
                amount = self.position.buy_amount(entry_price)
                if amount <= 0:
                    continue
                trades.append(Trade(
                    ticker=ticker,
                    name=name,
                    buy_time=entry_date.strftime("%Y-%m-%d"),
                    buy_amount=amount,
                    buy_price=entry_price,
                    buy_reason=self.BUY_REASONS["model_bullish"],
                    score=float(bull_prob[k - (seq_len - 1)]),
                ))
                position_open = True
            else:
                if j <= entry_pos:
                    continue  # 买入当日不可卖出（T+1）
                trade = trades[-1]
                # 持仓期间每日收盘用最新预测判断次日：转跌卖出 / 持有满 N 日时间退出
                sell_reason = None
                k = real_map.get(j - 1)
                if (k is not None and k >= seq_len - 1
                        and int(pred_cls[k - (seq_len - 1)]) in _BEAR_CLASSES):
                    sell_reason = self.SELL_REASONS["model_bearish"]
                elif j - entry_pos >= self.hold_days:
                    sell_reason = self.SELL_REASONS["hold_days"]

                if sell_reason is not None:
                    if j + 1 < len(df) and dates.iloc[j + 1] <= end_ts:
                        trade.sell_time = dates.iloc[j + 1].strftime("%Y-%m-%d")
                        trade.sell_amount = self.position.sell_amount(trade.buy_amount)
                        trade.sell_price = float(open_.iloc[j + 1])
                        trade.sell_reason = sell_reason
                        position_open = False
                        continue
                    sell_reason = self.SELL_REASONS["end_of_backtest"]
                if date >= end_ts or j == len(df) - 1:
                    trade.sell_time = date.strftime("%Y-%m-%d")
                    trade.sell_amount = self.position.sell_amount(trade.buy_amount)
                    trade.sell_price = float(close.iloc[j])
                    trade.sell_reason = sell_reason or self.SELL_REASONS["end_of_backtest"]
                    position_open = False

        return trades
