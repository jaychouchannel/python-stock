import os
import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import datetime

os.environ['NO_PROXY'] = '*'
os.environ['HTTP_PROXY'] = ""
os.environ['HTTPS_PROXY'] = ""


def get_stock_data(symbol):
    today = datetime.datetime.now().strftime('%Y%m%d')
    file_name = f"{symbol}_data_v2.csv"
    print(f"\n[1/3] 正在调取 {symbol} 的历史行情...")
    try:
        # 获取包含最高、最低价的数据，用于计算真实波动幅度 (ATR)
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", end_date=today, adjust="hfq")
        df.to_csv(file_name, index=False)
        return df, file_name
    except Exception as e:
        print(f"❌ 数据获取失败: {e}")
        return None, None


def calculate_indicators(df):
    """纯手工计算高级技术指标"""
    # 1. 基础涨跌幅
    df['Return'] = df['收盘'].pct_change()

    # 2. RSI (相对强弱指标，周期 14 天)
    delta = df['收盘'].diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    ema_up = up.ewm(com=13, adjust=False).mean()
    ema_down = down.ewm(com=13, adjust=False).mean()
    rs = ema_up / ema_down
    df['RSI'] = 100 - (100 / (1 + rs))

    # 3. ATR (真实波动幅度，周期 14 天)
    high_low = df['最高'] - df['最低']
    high_close = np.abs(df['最高'] - df['收盘'].shift())
    low_close = np.abs(df['最低'] - df['收盘'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df['ATR'] = true_range.rolling(14).mean()

    return df


def train_and_predict(df, symbol):
    print(f"[2/3] 正在计算 RSI 与 ATR，构建进阶特征...")
    df = calculate_indicators(df)

    # 构造历史特征
    for i in range(1, 4):
        df[f'Lag_Ret_{i}'] = df['Return'].shift(i)

    # 预测目标：严格过滤噪音，只有涨幅 > 0.5% 才算有效上涨(1)
    df['Target'] = (df['Return'].shift(-1) > 0.005).astype(int)

    # 特征列表加入 RSI
    features = [f'Lag_Ret_{i}' for i in range(1, 4)] + ['RSI']
    df_ai = df[features + ['Target', '收盘', 'ATR']].dropna()

    print(f"[3/3] AI 正在学习市场动量规律...")
    split = int(len(df_ai) * 0.8)
    train, test = df_ai.iloc[:split], df_ai.iloc[split:]

    model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42)
    model.fit(train[features], train['Target'])

    acc = accuracy_score(test['Target'], model.predict(test[features]))

    # 获取最新一天的数据进行策略生成
    latest_data = df_ai.tail(1)
    latest_x = latest_data[features]
    pred = model.predict(latest_x)[0]

    current_price = latest_data['收盘'].values[0]
    current_atr = latest_data['ATR'].values[0]

    # --- 打印量化分析报告 ---
    print("\n" + "=" * 50)
    print(f"📊 进阶量化报告 - 代码: {symbol}")
    print(f"📈 严格趋势回测胜率: {acc:.2%} (目标为次日实质性上涨)")
    print("-" * 50)

    if pred == 1:
        print("🔮 AI 核心观点: 【看多】 (动量与历史规律共振)")
        print("\n🛠️ 操作策略建议 (基于 ATR 波动率计算):")
        # 逢低埋伏：收盘价向下回撤 0.2 个 ATR
        buy_price = current_price - (0.2 * current_atr)
        # 止盈：向上 1.5 个 ATR
        tp_price = buy_price + (1.5 * current_atr)
        # 止损：向下 1 个 ATR
        sl_price = buy_price - (1.0 * current_atr)

        print(f"   ▶ 委托挂单: 建议在 {buy_price:.2f} 元附近埋伏建仓")
        print(f"   ▶ 止盈目标: 达到 {tp_price:.2f} 元分批获利了结")
        print(f"   ▶ 止损底线: 跌破 {sl_price:.2f} 元无条件平仓")
        print("   ▶ 建议持仓: 3-5 个交易日，不破止损则持有等待趋势展开")
    else:
        print("🔮 AI 核心观点: 【观望 / 看空】")
        print("\n🛠️ 操作策略建议:")
        print("   ▶ 风险提示: 当前技术面胜率不足，建议空仓等待或寻找下行支撑。")
        print(f"   ▶ 下方关键支撑位参考 (收盘价 - 1.5*ATR): {(current_price - 1.5 * current_atr):.2f} 元")

    print("=" * 50)


if __name__ == "__main__":
    print("✨ AI 量化策略生成器 V2.0 ✨")
    user_input = input("请输入测试代码（如 600519）: ").strip()
    if user_input:
        stock_df, _ = get_stock_data(user_input)
        if stock_df is not None:
            train_and_predict(stock_df, user_input)