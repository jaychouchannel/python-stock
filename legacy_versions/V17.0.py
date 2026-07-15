import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import datetime

# --- 1. 环境配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def get_v13_data(symbol):
    print(f"\n[1/5] 正在提取 {symbol} 深度行情并计算成交量因子...")
    try:
        # 获取后复权数据
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", adjust="hfq")
        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()
        return df
    except Exception as e:
        print(f"❌ 抓取失败: {e}")
        return None


def engineer_v13(df):
    df = df.copy()
    df['Ret'] = df['收盘'].pct_change()

    # 均线系统
    df['MA5'] = df['收盘'].rolling(5).mean()
    df['MA20'] = df['收盘'].rolling(20).mean()
    df['MA60'] = df['收盘'].rolling(60).mean()

    # 【核心改进】成交量倍率：识别主力是否进场
    df['Vol_MA5'] = df['成交量'].rolling(5).mean()
    df['Vol_Ratio'] = df['成交量'] / df['Vol_MA5'].shift(1)

    # 【核心改进】初始化 Trend_Score 为浮点型，防止报错
    df['Trend_Score'] = 0.0
    # 1.0 代表大趋势确认（股价在生命线上）
    df.loc[df['收盘'] > df['MA60'], 'Trend_Score'] = 1.0
    # 0.3 代表侦察兵信号（短线金叉 + 成交量放大）
    df.loc[(df['MA5'] > df['MA20']) & (df['Vol_Ratio'] > 1.5) & (df['收盘'] <= df['MA60']), 'Trend_Score'] = 0.3

    # 波动率 (用于追踪止盈)
    high_low = df['最高'] - df['最低']
    high_close = (df['最高'] - df['收盘'].shift()).abs()
    low_close = (df['最低'] - df['收盘'].shift()).abs()
    df['ATR'] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1).rolling(14).mean()

    # RSI 动能
    delta = df['收盘'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))

    # 预测目标：明日是否上涨
    df['Target'] = (df['Ret'].shift(-1) > 0).astype(int)
    return df.dropna()


def run_v13_engine(df, symbol):
    # 使用 RSI、成交量倍率和趋势得分作为核心特征
    features = ['RSI', 'Vol_Ratio', 'Trend_Score']
    test_start = pd.to_datetime("2024-01-01")
    train = df[df['日期'] < test_start]
    test = df[df['日期'] >= test_start].copy()

    # 强化森林模型
    model = RandomForestClassifier(n_estimators=1000, max_depth=8, random_state=42)
    model.fit(train[features], train['Target'])
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    # --- 核心交易仿真：追踪止盈逻辑 ---
    positions = []
    current_pos = 0.0
    highest_price_since_entry = 0.0

    for i in range(len(test)):
        row = test.iloc[i]
        price = row['收盘']
        atr = row['ATR']

        # 初始目标仓位逻辑
        if row['Prob'] > 0.55:  # 提高准入门槛
            if row['Trend_Score'] == 1.0:
                target_pos = 1.0  # 大趋势持仓
            elif row['Trend_Score'] == 0.3:
                target_pos = 0.3  # 先遣试探
            else:
                target_pos = 0.0
        else:
            target_pos = 0.0

        # 【核心改进】追踪止盈保护
        if current_pos > 0:
            highest_price_since_entry = max(highest_price_since_entry, price)
            # 如果从持仓后的最高点跌掉 1.5 倍 ATR，强制平仓锁利
            if price < (highest_price_since_entry - 1.5 * atr):
                target_pos = 0.0
        else:
            highest_price_since_entry = price

        current_pos = target_pos
        positions.append(current_pos)

    test['Pos'] = positions
    # 计算收益，考虑印花税与佣金 (约 0.12%)
    test['Strategy_Ret'] = test['Pos'] * test['Ret'] - test['Pos'].diff().abs().fillna(0) * 0.0012
    test['Equity'] = (1 + test['Strategy_Ret']).cumprod() * 100000
    test['Base_Equity'] = (1 + test['Ret']).cumprod() * 100000

    plot_v13_results(test, symbol)


def plot_v13_results(df, symbol):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [3, 1]})

    # 净值图
    ax1.plot(df['日期'], df['Equity'], color='#E31A1C', lw=3, label='V13.0 (追踪止盈+成交量确认)')
    ax1.plot(df['日期'], df['Base_Equity'], color='gray', ls='--', alpha=0.5, label='基准持股')
    ax1.set_title(f"{symbol} V13.0 实战测试成果", fontsize=20)
    ax1.legend(loc='upper left')
    ax1.grid(alpha=0.3)

    # 仓位状态图
    ax2.fill_between(df['日期'], df['Pos'], 0, color='skyblue', alpha=0.5, label='实时动态仓位')
    ax2.set_ylabel("持仓比例")
    ax2.set_ylim(0, 1.1)
    ax2.legend(loc='upper left')
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    plt.show()

    # 核心归因报告
    final_equity = df['Equity'].iloc[-1]
    sharpe = (df['Strategy_Ret'].mean() / df['Strategy_Ret'].std()) * np.sqrt(252) if df[
                                                                                          'Strategy_Ret'].std() != 0 else 0
    mdd = ((df['Equity'] - df['Equity'].cummax()) / df['Equity'].cummax()).min()

    print(f"\n" + "=" * 50)
    print(f"📊 V13.0 成果报告 | 标的: {symbol}")
    print(f"● 最终资产: {final_equity:,.2f} 元")
    print(f"● 累计收益率: {((final_equity / 100000) - 1):.2%}")
    print(f"● 夏普比率: {sharpe:.4f}")
    print(f"● 最大回撤: {mdd:.2%}")
    print(f"● 当前状态: {'持仓中' if df['Pos'].iloc[-1] > 0 else '空仓观望'}")
    print("=" * 50 + "\n")


# --- 启动函数 ---
if __name__ == "__main__":
    stock_code = input("请输入要测试的代码（如 601868 或 600519）: ").strip()
    data = get_v13_data(stock_code)
    if data is not None:
        data = engineer_v13(data)
        run_v13_engine(data, stock_code)