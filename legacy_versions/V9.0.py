import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import datetime

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def get_v10_data(symbol):
    print(f"\n[1/5] 提取 {symbol} 深度行情与趋势因子...")
    today = datetime.datetime.now().strftime('%Y%m%d')
    try:
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", end_date=today, adjust="hfq")
        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()
        return df
    except Exception as e:
        print(f"❌ 数据获取失败: {e}");
        return None


def engineer_v10(df):
    df['Ret'] = df['收盘'].pct_change()

    # 1. 趋势核心：60日均线距离 (判断是否在多头排列中)
    df['MA60'] = df['收盘'].rolling(60).mean()
    df['Dist_MA60'] = (df['收盘'] - df['MA60']) / df['MA60']

    # 2. 动量核心：MACD 柱状图 (判断趋势动能)
    exp1 = df['收盘'].ewm(span=12).mean()
    exp2 = df['收盘'].ewm(span=26).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=9).mean()
    df['MACD_Hist'] = macd - signal

    # 3. 超买超卖：RSI
    delta = df['收盘'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))

    # 4. 波动平滑：ATR 相对值
    df['ATR'] = (df['最高'] - df['最低']).rolling(14).mean() / df['收盘']

    df['Target'] = (df['Ret'].shift(-1) > 0).astype(int)
    return df.dropna()


def run_v10_engine(df, symbol):
    features = ['Dist_MA60', 'MACD_Hist', 'RSI', 'ATR']
    test_start = pd.to_datetime("2024-01-01")
    train = df[df['日期'] < test_start]
    test = df[df['日期'] >= test_start].copy()

    # 训练：增加树的数量，降低过拟合
    model = RandomForestClassifier(n_estimators=1000, max_depth=5, random_state=42)
    model.fit(train[features], train['Target'])
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    # --- 核心改进：持仓惯性策略 ---
    signals = []
    current_pos = 0
    for p in test['Prob']:
        if current_pos == 0:
            if p > 0.52:  # 入场门槛
                current_pos = 1
        else:
            if p < 0.48:  # 出场门槛（给一点容错空间，防止震荡）
                current_pos = 0
        signals.append(current_pos)

    test['Signal'] = signals
    test['Strategy_Ret'] = test['Signal'] * test['Ret'] - test['Signal'].diff().abs().fillna(0) * 0.001
    test['Equity'] = (1 + test['Strategy_Ret']).cumprod() * 100000
    test['Base_Equity'] = (1 + test['Ret']).cumprod() * 100000

    # 输出分析
    print_v10_report(test, symbol)
    plot_v10(test, symbol)


def print_v10_report(df, symbol):
    # 指标计算
    total_ret = (df['Equity'].iloc[-1] / 100000) - 1
    base_ret = (df['Base_Equity'].iloc[-1] / 100000) - 1
    ann_ret = (1 + total_ret) ** (252 / len(df)) - 1
    mdd = ((df['Equity'] - df['Equity'].cummax()) / df['Equity'].cummax()).min()
    sharpe = (df['Strategy_Ret'].mean() / df['Strategy_Ret'].std()) * np.sqrt(252)

    print("\n" + "📊" + "=" * 50 + "📊")
    print(f"  STRATEGY V10.0 | {symbol} | 趋势对齐版")
    print("-" * 54)
    table_data = [
        ["最终净值", f"{df['Equity'].iloc[-1]:.2f}", f"累计收益", f"{total_ret:.2%}"],
        ["基准收益", f"{base_ret:.2%}", f"超额Alpha", f"{total_ret - base_ret:.2%}"],
        ["年化收益", f"{ann_ret:.2%}", f"最大回撤", f"{mdd:.2%}"],
        ["夏普比率", f"{sharpe:.4f}", f"胜率",
         f"{(df[df['Strategy_Ret'] > 0].shape[0] / df[df['Signal'] == 1].shape[0] if df[df['Signal'] == 1].shape[0] > 0 else 0):.2%}"]
    ]
    for row in table_data:
        print(f"  {row[0]}: {row[1]:<12} | {row[2]}: {row[3]}")
    print("-" * 54)
    prob = df['Prob'].iloc[-1]
    print(f"  [实时研判] 信心指数: {prob:.2%}  指令: {'持仓/买入' if prob > 0.5 else '空仓/卖出'}")
    print("📊" + "=" * 50 + "📊\n")


def plot_v10(df, symbol):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [3, 1]})
    ax1.plot(df['日期'], df['Equity'], color='#E31A1C', lw=3, label='V10 趋势策略')
    ax1.plot(df['日期'], df['Base_Equity'], color='#333333', lw=1.5, ls='--', alpha=0.6, label='基准(工行持股)')
    ax1.set_title(
        f"{symbol} 趋势对齐回测 (Sharpe: {df['Strategy_Ret'].mean() / df['Strategy_Ret'].std() * np.sqrt(252):.2f})",
        fontsize=22)
    ax1.legend(loc='upper left', fontsize=12);
    ax1.grid(alpha=0.3)

    dd = (df['Equity'] - df['Equity'].cummax()) / df['Equity'].cummax()
    ax2.fill_between(df['日期'], dd, 0, color='#1F78B4', alpha=0.3)
    ax2.set_ylabel("回撤幅度");
    ax2.grid(alpha=0.3)
    plt.tight_layout();
    plt.show()


if __name__ == "__main__":
    code = input("请输入代码 (如 601398): ").strip()
    data = get_v10_data(code)
    if data is not None:
        data = engineer_v10(data)
        run_v10_engine(data, code)