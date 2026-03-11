import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import datetime

# --- 1. 环境配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def get_v12_data(symbol):
    print(f"\n[1/5] 提取 {symbol} 深度行情，正在计算先遣因子...")
    try:
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", adjust="hfq")
        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()
        return df
    except Exception as e:
        print(f"❌ 抓取失败: {e}");
        return None


def engineer_v12(df):
    df['Ret'] = df['收盘'].pct_change()

    # 【慢线】生命线
    df['MA60'] = df['收盘'].rolling(60).mean()
    # 【快线】侦察线
    df['MA5'] = df['收盘'].rolling(5).mean()
    df['MA20'] = df['收盘'].rolling(20).mean()

    # 趋势状态：1=多头排列, 0.5=短线金叉, 0=空头
    df['Trend_Score'] = 0.0
    df.loc[df['收盘'] > df['MA60'], 'Trend_Score'] = 1.0
    df.loc[(df['MA5'] > df['MA20']) & (df['收盘'] <= df['MA60']), 'Trend_Score'] = 0.3  # 先遣信号

    # 波动率与动能
    df['ATR'] = (df['最高'] - df['最低']).rolling(14).mean() / df['收盘']
    delta = df['收盘'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))

    df['Target'] = (df['Ret'].shift(-1) > 0).astype(int)
    return df.dropna()


def run_v12_engine(df, symbol):
    features = ['RSI', 'ATR', 'Trend_Score']
    test_start = pd.to_datetime("2024-01-01")
    train = df[df['日期'] < test_start]
    test = df[df['日期'] >= test_start].copy()

    model = RandomForestClassifier(n_estimators=800, max_depth=6, random_state=42)
    model.fit(train[features], train['Target'])
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    # --- V12 核心：分两阶梯入场 ---
    positions = []
    current_pos = 0

    for i in range(len(test)):
        row = test.iloc[i]
        target_pos = 0

        # 逻辑：不见信号不撒鹰，见了信号分批上
        if row['Prob'] > 0.52:
            if row['Trend_Score'] == 1.0:  # 核心趋势确认
                # 根据波动率计算主仓位
                vol_adj = (0.06 / row['ATR'])
                target_pos = min(max(vol_adj, 0.4), 1.0)
            elif row['Trend_Score'] == 0.3:  # 先遣侦察信号
                target_pos = 0.25  # 哪怕没过MA60，只要短线金叉就先入 25% 仓

        # 止损/撤退逻辑：AI 信心崩溃或跌破短线支撑
        if row['Prob'] < 0.45:
            target_pos = 0

        positions.append(target_pos)

    test['Pos'] = positions
    # 交易磨损略微调高，模拟实战滑点
    test['Strategy_Ret'] = test['Pos'] * test['Ret'] - test['Pos'].diff().abs().fillna(0) * 0.0015
    test['Equity'] = (1 + test['Strategy_Ret']).cumprod() * 100000
    test['Base_Equity'] = (1 + test['Ret']).cumprod() * 100000

    print_v12_report(test, symbol)
    plot_v12(test, symbol)


def print_v12_report(df, symbol):
    total_ret = (df['Equity'].iloc[-1] / 100000) - 1
    sharpe = (df['Strategy_Ret'].mean() / df['Strategy_Ret'].std()) * np.sqrt(252)
    mdd = ((df['Equity'] - df['Equity'].cummax()) / df['Equity'].cummax()).min()

    print(f"\n⚡ V12.0 先遣增强报告 | {symbol}")
    print(f"| 期末资产: {df['Equity'].iloc[-1]:.2f} | 累计收益: {total_ret:.2%}")
    print(f"| 夏普比率: {sharpe:.4f} | 最大回撤: {mdd:.2%}")
    print(f"| 当前仓位: {df['Pos'].iloc[-1]:.1%} | 活跃度: {df[df['Pos'] > 0].shape[0] / len(df):.1%}")


def plot_v12(df, symbol):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [3, 1]})

    # 净值
    ax1.plot(df['日期'], df['Equity'], color='#D62728', lw=3, label='V12.0 (先遣增强)')
    ax1.plot(df['日期'], df['Base_Equity'], color='#7F7F7F', ls='--', alpha=0.5, label='基准')
    ax1.set_title(
        f"{symbol} 入场提速实验 (Sharpe: {((df['Strategy_Ret'].mean() / df['Strategy_Ret'].std()) * np.sqrt(252)):.2f})",
        fontsize=20)
    ax1.legend(loc='upper left')

    # 仓位
    ax2.fill_between(df['日期'], df['Pos'], 0, color='#1F78B4', alpha=0.4, label='实时动态仓位')
    ax2.set_ylabel("仓位比例")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    code = input("输入代码（尝试 600519 或 002715）: ").strip()
    data = get_v12_data(code)
    if data is not None:
        data = engineer_v12(data)
        run_v12_engine(data, code)