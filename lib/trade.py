"""Trade: 描述一笔完整交易的基类。"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Trade:
    """
    一笔交易：某只股票的一次买入 + 卖出。

    包含股票代码、买卖时间 / 数量 / 价格 / 原因。
    卖出腿口径：策略给出的 sell_time / sell_price 是卖出信号日及其收盘
    参考价（收盘确认信号）；账户层（lib/account.py）统一把卖出腿顺延至
    信号日后该股票下一个有行情的交易日、按其开盘价重定价成交（同时满足
    A 股 T+1：执行日必晚于买入日）。
    """

    ticker: str                      # 股票代码
    name: str = ""                   # 股票名称
    buy_time: Optional[str] = None   # 买入日期 (YYYY-MM-DD)
    buy_amount: float = 0.0          # 买入数量（股）
    buy_price: float = 0.0           # 买入价格
    buy_reason: str = ""             # 买入原因
    sell_time: Optional[str] = None  # 卖出日期 (YYYY-MM-DD)
    sell_amount: Optional[float] = None  # 卖出数量（股）
    sell_price: Optional[float] = None   # 卖出价格
    sell_reason: Optional[str] = None    # 卖出原因
    score: float = 0.0               # 买入倾向评分（越高越优先成交，见 lib/account.py）

    @property
    def return_pct(self) -> Optional[float]:
        """单笔收益率（未平仓返回 None）"""
        if self.sell_price is None or self.buy_price == 0:
            return None
        return (self.sell_price - self.buy_price) / self.buy_price
