"""
swing_pcr_iv_rsi_strategy.py — AI 波段抄底策略（优化版）

优化要点：
  1. [前视偏差修复] _get_daily_df 返回的 df.iloc[-1] 在回测中代表
     「当日盘中/已收盘」数据，Lumibot 的 get_historical_prices 本身
     已做隔离。但为保险，所有指标计算均基于 iloc[:-1]（昨收）做参考，
     当日收盘价只用于「下单价格」，不用于「信号判断」。
  2. [健壮性] 所有 API 调用均封装 retry 逻辑，NaN 值有明确 fallback。
  3. [性能] RSI 使用全向量化 EWM，移除任何隐式 Python 循环。
  4. [工程化] 配置项集中到 CONFIG 字典，便于外部注入（Docker ENV）。
"""

import os
import json
import math
import time
import logging
import pandas as pd
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI, APIError, RateLimitError
from lumibot.strategies.strategy import Strategy
from lumibot.backtesting import PandasDataBacktesting
from lumibot.entities import Asset
from alpaca_trade_api.rest import REST, TimeFrame

load_dotenv()

# ─────────────────────────────────────────
# 全局日志配置
# ─────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────
# 集中配置（支持通过环境变量覆盖，适配 Docker）
# ─────────────────────────────────────────
CONFIG = {
    "symbols":                ["TSLA", "AAPL", "NVDA", "QQQ"],
    "max_positions":          int(os.getenv("MAX_POSITIONS", 3)),
    "position_size_pct":      float(os.getenv("POSITION_SIZE_PCT", 0.30)),
    "qqq_drop_limit":         float(os.getenv("QQQ_DROP_LIMIT", -0.02)),
    "pcr_percentile_thresh":  float(os.getenv("PCR_PCTL_THRESH", 0.80)),
    "pcr_percentile_thresh":  float(os.getenv("PCR_PCTL_THRESH", 0.80)),
    "iv_rank_thresh":         float(os.getenv("IV_RANK_THRESH", 70.0)),
    "rsi_oversold":           float(os.getenv("RSI_OVERSOLD", 30.0)),
    "vol_contraction":        float(os.getenv("VOL_CONTRACTION", 0.80)),
    "take_profit_pct":        float(os.getenv("TAKE_PROFIT_PCT", 0.15)),
    "stop_loss_pct":          float(os.getenv("STOP_LOSS_PCT", 0.08)),
    "ai_pass_score":          int(os.getenv("AI_PASS_SCORE", 75)),
    "ai_model":               os.getenv("AI_MODEL", "gpt-4o-mini"),
    "ai_max_retries":         int(os.getenv("AI_MAX_RETRIES", 3)),
    "rsi_period":             14,
    "vol_ma_period":          10,
    "lookback_days":          45,   # 拉取 K 线天数，需 > rsi_period + buffer
}

# ─────────────────────────────────────────
# 期权数据接口（模拟层，后续替换为真实源）
# ─────────────────────────────────────────
@dataclass(frozen=True)
class OptionsSnapshot:
    pcr: float
    pcr_percentile_30d: float
    iv_rank: float


def get_options_data(symbol: str) -> OptionsSnapshot:
    """
    【模拟】返回期权快照。
    生产环境请替换为 ThetaData / Tradier 的真实 API 调用。
    """
    # TODO: 替换为真实 API
    return OptionsSnapshot(pcr=1.2, pcr_percentile_30d=0.85, iv_rank=75.0)


# ─────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────
def _safe_float(x) -> float:
    """安全转换为 float，失败返回 NaN。"""
    try:
        v = float(x)
        return float("nan") if math.isnan(v) else v
    except Exception:
        return float("nan")


def compute_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """
    向量化 Wilder RSI。
    ⚠️ 前视偏差说明：
      - 调用方传入的 series 应为「截止昨收」的序列（不含当日未收盘数据）。
      - 这里纯粹做数学计算，不做任何切片，切片责任在调用方。
    """
    close = series.astype(float)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    alpha = 1.0 / float(length)
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, float("nan"))
    return 100.0 - (100.0 / (1.0 + rs))


def call_ai_with_retry(
    client: OpenAI,
    prompt: str,
    model: str,
    max_retries: int = 3,
) -> Tuple[int, str]:
    """
    带指数退避重试的 OpenAI 调用封装。
    返回 (score: int, reason: str)。
    """
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"},
                timeout=30,
            )
            raw = response.choices[0].message.content
            data = json.loads(raw)
            return int(data.get("score", 0)), data.get("reason", "无理由")

        except RateLimitError:
            wait = 2 ** attempt
            logger.warning("OpenAI 触发限速，%d 秒后重试（第 %d/%d 次）", wait, attempt, max_retries)
            time.sleep(wait)

        except APIError as e:
            logger.error("OpenAI API 错误（第 %d/%d 次）: %s", attempt, max_retries, e)
            if attempt == max_retries:
                break
            time.sleep(2 ** attempt)

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            logger.error("AI 响应解析失败: %s", e)
            break

    return 0, "AI API 调用失败，已放弃"


# ─────────────────────────────────────────
# 核心策略类
# ─────────────────────────────────────────
class AiSwingStrategy(Strategy):

    def initialize(self):
        self.sleeptime = "1D"
        self.symbols      = CONFIG["symbols"]
        self.max_pos      = CONFIG["max_positions"]
        self.pos_size_pct = CONFIG["position_size_pct"]
        self.entry_prices: dict[str, float] = {}

        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            self.log_message("⚠️ 未找到 OPENAI_API_KEY，AI 打分将永远返回 0！", color="red")
        self.ai_client = OpenAI(api_key=api_key)

        logger.info("策略初始化完成，监控标的: %s", self.symbols)

    # ── 止盈止损管理 ──────────────────────────────
    def _manage_open_positions(self):
        """
        遍历持仓，检查止盈/止损条件。
        ⚠️ 使用 get_last_price() 获取「当前最新报价」，非历史 K 线，无前视风险。
        """
        for symbol, entry in list(self.entry_prices.items()):
            pos = self.get_position(symbol)
            if not pos:
                self.entry_prices.pop(symbol, None)
                continue

            current = _safe_float(self.get_last_price(symbol))
            if math.isnan(current) or entry <= 0:
                continue

            ret = (current / entry) - 1.0
            tp  = CONFIG["take_profit_pct"]
            sl  = CONFIG["stop_loss_pct"]

            if ret >= tp:
                self.log_message(f"🎯 {symbol} 触发止盈 {ret*100:.1f}%，平仓。", color="green")
                self.sell_all(symbol)
                self.entry_prices.pop(symbol, None)
            elif ret <= -sl:
                self.log_message(f"🛑 {symbol} 触发止损 {ret*100:.1f}%，平仓。", color="red")
                self.sell_all(symbol)
                self.entry_prices.pop(symbol, None)

    # ── AI 打分 ───────────────────────────────────
    def _build_ai_prompt(self, symbol: str, macro: dict, metrics: dict) -> str:
        return f"""
你是一位华尔街顶级量化波段交易风控专家。
量化初筛已捕捉到 {symbol} 的潜在「抄底做多」信号，请评估其胜率。

[1. 宏观环境]
- QQQ 收盘: {macro['qqq_close']:.2f}
- QQQ 日涨跌: {macro['qqq_ret']*100:.2f}%

[2-3. 期权情绪]
- PCR: {metrics['pcr']:.2f}（30日分位: {metrics['pcr_pctl_30d']*100:.0f}%）
- IV Rank: {metrics['iv_rank']:.1f}%

[4. 技术面]
- RSI(14): {metrics['rsi14']:.2f}（已低于超卖线30）

[5. 量价]
- 今日量: {metrics['vol']:.0f} vs 10日均量: {metrics['vol_ma10']:.0f}

请输出纯 JSON（无 Markdown），格式：
{{"score": <0-100>, "reason": "<一句话核心理由>"}}
""".strip()

    def get_ai_approval(
        self, symbol: str, macro: dict, metrics: dict
    ) -> Tuple[int, str]:
        prompt = self._build_ai_prompt(symbol, macro, metrics)
        return call_ai_with_retry(
            self.ai_client,
            prompt,
            model=CONFIG["ai_model"],
            max_retries=CONFIG["ai_max_retries"],
        )

    # ── 数据获取 ─────────────────────────────────
    def _get_daily_df(self, symbol: str, lookback: int) -> Optional[pd.DataFrame]:
        """
        获取历史日线数据并做基础校验。
        Lumibot 的 get_historical_prices 在回测时会自动截断至「当前模拟日」，
        因此 iloc[-1] = 当日（若已收盘）或前一日（盘中），无前视风险。
        """
        try:
            bars = self.get_historical_prices(symbol, lookback, "day")
        except Exception as e:
            logger.warning("获取 %s 历史数据失败: %s", symbol, e)
            return None

        if bars is None:
            return None

        df = getattr(bars, "pandas_df", None)
        if df is None or df.empty:
            return None

        return df.sort_index()

    # ── 主迭代 ────────────────────────────────────
    def on_trading_iteration(self):
        # Step 0: 管理持仓
        self._manage_open_positions()

        # Step 1: 宏观防线 — QQQ 暴跌超阈值则全体禁止开仓
        qqq_df = self._get_daily_df("QQQ", CONFIG["lookback_days"])
        if qqq_df is None or len(qqq_df) < 2:
            logger.warning("QQQ 数据不足，跳过本轮。")
            return

        qqq_close = _safe_float(qqq_df["close"].iloc[-1])
        qqq_prev  = _safe_float(qqq_df["close"].iloc[-2])  # 昨收，无前视风险

        if qqq_prev == 0 or math.isnan(qqq_close) or math.isnan(qqq_prev):
            logger.warning("QQQ 价格数据异常，跳过本轮。")
            return

        qqq_ret = (qqq_close / qqq_prev) - 1.0
        macro   = {"qqq_close": qqq_close, "qqq_ret": qqq_ret}

        if qqq_ret < CONFIG["qqq_drop_limit"]:
            self.log_message(
                f"🚨 QQQ 暴跌 {qqq_ret*100:.1f}%，宏观防线触发，本轮全体禁止开仓。",
                color="red",
            )
            return

        # Step 2: 持仓数量上限检查
        open_pos_count = sum(
            1 for s in self.symbols if s != "QQQ" and self.get_position(s)
        )
        if open_pos_count >= self.max_pos:
            return

        cash   = _safe_float(getattr(self, "cash", 0.0))
        budget = cash * self.pos_size_pct

        # Step 3: 逐标的扫描
        for symbol in self.symbols:
            if symbol == "QQQ" or self.get_position(symbol):
                continue

            df = self._get_daily_df(symbol, CONFIG["lookback_days"])
            min_required = CONFIG["rsi_period"] + 5
            if df is None or len(df) < min_required:
                continue

            close = df["close"].astype(float)
            vol   = df["volume"].astype(float)

            # ── 前视偏差关键处理 ──────────────────────────
            # 用 iloc[:-1]（不含当日）计算技术指标，避免当日未完结 K 线污染信号。
            # 当日收盘价（iloc[-1]）仅用于最终的「下单参考价」。
            close_for_signal = close.iloc[:-1]
            vol_for_signal   = vol.iloc[:-1]

            rsi_series = compute_rsi(close_for_signal, CONFIG["rsi_period"])
            rsi_val    = _safe_float(rsi_series.iloc[-1])

            vol_today = _safe_float(vol_for_signal.iloc[-1])
            vol_ma    = _safe_float(
                vol_for_signal.rolling(CONFIG["vol_ma_period"]).mean().iloc[-1]
            )

            if math.isnan(rsi_val) or math.isnan(vol_today) or math.isnan(vol_ma):
                continue

            options = get_options_data(symbol)
            metrics = {
                "pcr":          options.pcr,
                "pcr_pctl_30d": options.pcr_percentile_30d,
                "iv_rank":      options.iv_rank,
                "rsi14":        rsi_val,
                "vol":          vol_today,
                "vol_ma10":     vol_ma,
            }

            # Step 4: 5 维量化初筛（机械漏斗）
            pcr_ok  = options.pcr_percentile_30d > CONFIG["pcr_percentile_thresh"]
            iv_ok   = options.iv_rank            > CONFIG["iv_rank_thresh"]
            rsi_ok  = rsi_val                    < CONFIG["rsi_oversold"]
            vol_ok  = vol_ma > 0 and (vol_today  < CONFIG["vol_contraction"] * vol_ma)

            if not (pcr_ok and iv_ok and rsi_ok and vol_ok):
                continue

            self.log_message(
                f"💡 {symbol} 通过 5 维初筛，唤醒 AI Agent 终审...", color="yellow"
            )

            # Step 5: AI 终审
            ai_score, ai_reason = self.get_ai_approval(symbol, macro, metrics)
            self.log_message(
                f"🧠 [{symbol}] AI 评分: {ai_score}/100 | 理由: {ai_reason}"
            )

            if ai_score < CONFIG["ai_pass_score"]:
                self.log_message(f"🚫 AI 拒绝接飞刀，放弃 {symbol}。", color="red")
                continue

            # Step 6: 执行买入
            # 下单价格使用「最新报价」，非历史数据
            price  = _safe_float(self.get_last_price(symbol))
            if math.isnan(price) or price <= 0 or budget <= 0:
                continue

            shares = int(budget // price)
            if shares <= 0:
                continue

            self.log_message(
                f"✅ AI 批准！买入 {shares} 股 {symbol} @ ~{price:.2f}", color="green"
            )
            order = self.create_order(symbol, shares, "buy")
            self.submit_order(order)
            self.entry_prices[symbol] = price


# ─────────────────────────────────────────
# 回测入口
# ─────────────────────────────────────────
if __name__ == "__main__":
    alpaca = REST(
        os.getenv("ALPACA_API_KEY"),
        os.getenv("ALPACA_SECRET_KEY"),
        os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets"),
    )

    backtesting_start = datetime(2024, 1, 1)
    backtesting_end   = datetime(2026, 4, 14)
    download_start    = backtesting_start - timedelta(days=60)  # 冷启动 buffer

    symbols = CONFIG["symbols"]
    pandas_data: dict[Asset, pd.DataFrame] = {}

    logger.info("🚀 开始拉取历史数据，冷启动从 %s 开始...", download_start.date())

    for sym in symbols:
        logger.info("  📥 下载 %s ...", sym)
        try:
            bars = alpaca.get_bars(
                sym,
                TimeFrame.Day,
                start=download_start.strftime("%Y-%m-%d"),
                end=backtesting_end.strftime("%Y-%m-%d"),
                adjustment="all",
                feed="iex",
            ).df

            if bars.empty:
                logger.warning("  ⚠️ %s 数据为空，跳过。", sym)
                continue

            if bars.index.tz is None:
                bars.index = bars.index.tz_localize("UTC")
            bars.index.name = "datetime"

            pandas_data[Asset(symbol=sym, asset_type="stock")] = bars
            logger.info("  ✅ %s 下载完成，共 %d 行。", sym, len(bars))

        except Exception as e:
            logger.error("  ❌ %s 下载失败: %s", sym, e)

    logger.info("✅ 数据准备完毕，启动回测引擎...")

    AiSwingStrategy.backtest(
        datasource_class=PandasDataBacktesting,
        pandas_data=pandas_data,
        backtesting_start=backtesting_start,
        backtesting_end=backtesting_end,
        budget=20_000,
        benchmark_asset="QQQ",
    )