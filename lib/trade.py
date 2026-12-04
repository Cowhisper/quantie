"""Trade: 描述一笔完整交易的基类。"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class Trade:
    """
    一笔交易：某只股票的一次买入 + 卖出。

    包含股票代码、买卖时间 / 数量 / 价格 / 原因。
    卖出腿口径（两阶段）：
    - 策略输出阶段：sell_time 是卖出条件收盘确认的日期（卖出信号日）；
      sell_price 虽填信号日收盘价，但收盘价收盘后才可知、难以真实成交，
      故不用于成交、账户层重定价时直接覆盖（下游只消费 sell_time）。
      账户层（lib/account.py）按 sell_time 把卖出腿顺延至其后该股票
      第一个有行情的交易日、按当日开盘价重定价成交（同时满足 A 股
      T+1：执行日必晚于买入日）。例外：回测区间结束的强制平仓腿
      sell_time 为区间最后交易日（forecast/模拟账户重跑时为末尾合成
      K 线，sell_price 为 NaN），区间内无后续行情时账户层将其作废、
      持仓保留至期末盯市。
    - 账户模拟输出阶段（回测报告 / 导出 / 模拟账户记录所见）：成交的
      卖出腿 sell_time / sell_price 为重定价后的实际成交日与当日开盘价。
    """

    ticker: str                      # 股票代码
    name: str = ""                   # 股票名称
    buy_time: Optional[str] = None   # 买入日期 (YYYY-MM-DD)
    buy_amount: float = 0.0          # 买入数量（股）
    buy_price: float = 0.0           # 买入价格
    buy_reason: str = ""             # 买入原因
    sell_time: Optional[str] = None  # 卖出信号日（收盘确认）；账户模拟后为实际成交日
    sell_amount: Optional[float] = None  # 卖出数量（股）
    sell_price: Optional[float] = None   # 信号日收盘价（不用于成交）；账户模拟后为成交日开盘价
    sell_reason: Optional[str] = None    # 卖出原因
    score: float = 0.0               # 买入倾向评分（越高越优先成交，见 lib/account.py）

    @property
    def return_pct(self) -> Optional[float]:
        """单笔收益率（未平仓返回 None）"""
        if self.sell_price is None or self.buy_price == 0:
            return None
        return (self.sell_price - self.buy_price) / self.buy_price
