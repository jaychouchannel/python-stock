import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import datetime

# --- 1. 环境配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def get_v11_data(symbol):
    print(f"\n[1/5] 提取 {symbol} 数据并注入金融工程特征...")
    try:
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", adjust="hfq")
        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()
        return df
    except Exception as e:
        print(f"❌ 抓取失败: {e}");
        return None


def engineer_v11(df):
    df['Ret'] = df['收盘'].pct_change()

    # 【核心1：趋势过滤器】60日均线决定“生还区”
    df['MA60'] = df['收盘'].rolling(60).mean()
    df['In_Trend'] = (df['收盘'] > df['MA60']).astype(int)

    # 【核心2：风险平价特征】ATR 波动率
    high_low = df['最高'] - df['最低']
    high_close = (df['最高'] - df['收盘'].shift()).abs()
    low_close = (df['最低'] - df['收盘'].shift()).abs()
    df['ATR'] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1).rolling(14).mean()

    # 【核心3：动能特征】
    df['RSI'] = 100 - (100 / (1 + df['收盘'].diff().where(df['收盘'].diff() > 0, 0).rolling(14).mean() /
                              (-df['收盘'].diff().where(df['收盘'].diff() < 0, 0)).rolling(14).mean()))

    df['Target'] = (df['Ret'].shift(-1) > 0).astype(int)
    return df.dropna()


def run_v11_engine(df, symbol):
    features = ['RSI', 'ATR', 'In_Trend']
    test_start = pd.to_datetime("2024-01-01")
    train = df[df['日期'] < test_start]
    test = df[df['日期'] >= test_start].copy()

    model = RandomForestClassifier(n_estimators=500, max_depth=6, random_state=42)
    model.fit(train[features], train['Target'])
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    # --- V11 核心改进：动态仓位逻辑 ---
    signals = []
    positions = []  # 记录每日仓位 (0.0 到 1.0)

    for i in range(len(test)):
        row = test.iloc[i]
        # 1. 基础信号：AI 信心 > 0.52 且 股价在 MA60 之上
        if row['Prob'] > 0.52 and row['In_Trend'] == 1:
            # 2. 动态仓位：波动率越大，买得越少 (用 1/ATR 的逻辑)
            # 这里的 0.05 是一个缩放因子，你可以根据个股调整
            pos = (0.05 / (row['ATR'] / row['收盘']))
            pos = min(max(pos, 0.1), 1.0)  # 最小持仓 10%，最大 100%
        else:
            pos = 0.0  # 不满足条件，坚决空仓
        positions.append(pos)

    test['Pos'] = positions
    # 计算收益：仓位 * 收益率 - 换仓手续费(0.0012)
    test['Strategy_Ret'] = test['Pos'] * test['Ret'] - test['Pos'].diff().abs().fillna(0) * 0.0012
    test['Equity'] = (1 + test['Strategy_Ret']).cumprod() * 100000
    test['Base_Equity'] = (1 + test['Ret']).cumprod() * 100000

    # 绘制更专业的图表
    plot_v11_pro(test, symbol)


def plot_v11_pro(df, symbol):
    fig = plt.figure(figsize=(20, 15))
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 1])

    # 1. 净值曲线
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(df['日期'], df['Equity'], color='#E31A1C', lw=3, label='V11 动态风险平价策略')
    ax1.plot(df['日期'], df['Base_Equity'], color='#333333', lw=1.5, ls='--', alpha=0.5, label='基准持股')
    ax1.set_title(f"{symbol} 终极风控回测", fontsize=20)
    ax1.legend(loc='upper left')
    ax1.grid(alpha=0.2)

    # 2. 动态仓位图 (这是新加的，让你看 AI 什么时候胆大，什么时候胆小)
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.fill_between(df['日期'], df['Pos'], 0, color='#1F78B4', alpha=0.4, label='实时仓位控制')
    ax2.set_ylabel("仓位比例")
    ax2.set_ylim(0, 1.1)
    ax2.legend(loc='upper left')

    # 3. 最大回撤
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    dd = (df['Equity'] - df['Equity'].cummax()) / df['Equity'].cummax()
    ax3.fill_between(df['日期'], dd, 0, color='green', alpha=0.2)
    ax3.set_ylabel("回撤压力")

    plt.tight_layout()
    plt.show()

    # 终端输出核心金融指标
    sharpe = (df['Strategy_Ret'].mean() / df['Strategy_Ret'].std()) * np.sqrt(252) if df[
                                                                                          'Strategy_Ret'].std() != 0 else 0
    mdd = dd.min()
    print(f"\n{'=' * 40}\n【V11.0 金融报告 | {symbol}】")
    print(f"● 夏普比率: {sharpe:.4f}")
    print(f"● 最大回撤: {mdd:.2%}")
    print(f"● 期末资产: {df['Equity'].iloc[-1]:,.2f} 元")
    print(f"● AI 当前建议仓位: {df['Pos'].iloc[-1]:.2%}")
    print(f"{'=' * 40}\n")


if __name__ == "__main__":
    code = input("输入测试代码: ").strip()
    data = get_v11_data(code)
    if data is not None:
        data = engineer_v11(data)
        run_v11_engine(data, code)