import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import warnings

# 忽略不必要的警告
warnings.filterwarnings('ignore')

# --- 1. 基础环境配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def get_v14_data(symbol):
    print(f"\n[1/5] 正在提取 {symbol} 深度行情并计算定制因子...")
    try:
        # 获取后复权数据，确保净值计算准确
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", adjust="hfq")
        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()
        return df
    except Exception as e:
        print(f"❌ 数据抓取失败: {e}");
        return None


def engineer_v14(df):
    df = df.copy()
    df['Ret'] = df['收盘'].pct_change()

    # 指标计算：均线系统
    df['MA5'] = df['收盘'].rolling(5).mean()
    df['MA20'] = df['收盘'].rolling(20).mean()
    df['MA60'] = df['收盘'].rolling(60).mean()

    # 【核心改进1】市场环境识别 (Regime Filter)
    # 计算20日波动箱体，识别是否处于“电梯震荡”
    rolling_max = df['最高'].rolling(20).max()
    rolling_min = df['最低'].rolling(20).min()
    df['Price_Box'] = (rolling_max - rolling_min) / df['收盘']

    # 【核心改进2】上影线占比（识别“渣男”程度）
    df['Upper_Shadow'] = (df['最高'] - df[['收盘', '开盘']].max(axis=1)) / (df['最高'] - df['最低'] + 1e-5)
    df['Avg_Shadow'] = df['Upper_Shadow'].rolling(10).mean()

    # 【核心改进3】成交量真伪验证
    df['Vol_MA5'] = df['成交量'].rolling(5).mean()
    df['Vol_Ratio'] = df['成交量'] / df['Vol_MA5'].shift(1)

    # 趋势状态分
    df['Trend_Score'] = 0.0
    df.loc[df['收盘'] > df['MA60'], 'Trend_Score'] = 1.0
    df.loc[(df['MA5'] > df['MA20']) & (df['Vol_Ratio'] > 1.5), 'Trend_Score'] = 0.3

    # 波动率 ATR (用于动态止损)
    high_low = df['最高'] - df['最低']
    df['ATR'] = high_low.rolling(14).mean()

    # 预测目标：明日是否上涨
    df['Target'] = (df['Ret'].shift(-1) > 0).astype(int)
    return df.dropna()


def run_v14_engine(df, symbol):
    # 组合特征集
    features = ['Price_Box', 'Vol_Ratio', 'Trend_Score', 'Avg_Shadow']
    test_start = pd.to_datetime("2024-01-01")
    train = df[df['日期'] < test_start]
    test = df[df['日期'] >= test_start].copy()

    # 训练森林，针对单只股票增加深度
    model = RandomForestClassifier(n_estimators=1000, max_depth=10, random_state=42)
    model.fit(train[features], train['Target'])
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    # --- V14 核心：带感知的仿真逻辑 ---
    positions = []
    current_pos = 0.0
    highest_price = 0.0
    entry_price = 0.0
    days_held = 0

    for i in range(len(test)):
        row = test.iloc[i]
        price = row['收盘']

        # A. 环境休眠识别：波动大且上影线多则强制空仓
        is_sleeping = row['Price_Box'] > 0.22 and row['Avg_Shadow'] > 0.45

        # B. 准入门槛：胜率过滤 Prob > 0.60
        if not is_sleeping and row['Prob'] > 0.60:
            target_pos = 1.0 if row['Trend_Score'] == 1.0 else 0.3
        else:
            target_pos = 0.0

        # C. 持仓期管理
        if current_pos > 0:
            days_held += 1
            highest_price = max(highest_price, price)

            # 动态止盈系数：影线越多，撤退越快
            stop_mult = 0.8 if row['Avg_Shadow'] > 0.35 else 1.6

            # 1. 追踪止盈
            if price < (highest_price - stop_mult * row['ATR']):
                target_pos = 0.0
            # 2. 时间止损：持仓3天不涨(>1%)就跑，不陪主力磨叽
            elif days_held >= 3 and (price / entry_price - 1) < 0.01:
                target_pos = 0.0
        else:
            days_held = 0;
            entry_price = price;
            highest_price = price

        current_pos = target_pos
        positions.append(current_pos)

    test['Pos'] = positions
    # 扣除印花税+佣金 (0.12%)
    test['Strategy_Ret'] = test['Pos'] * test['Ret'] - test['Pos'].diff().abs().fillna(0) * 0.0012
    test['Equity'] = (1 + test['Strategy_Ret']).cumprod() * 100000
    test['Base_Equity'] = (1 + test['Ret']).cumprod() * 100000

    plot_v14_final(test, symbol)


def plot_v14_final(df, symbol):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(20, 15), gridspec_kw={'height_ratios': [3, 1, 1]})

    # 1. 净值走势
    ax1.plot(df['日期'], df['Equity'], color='#E31A1C', lw=3, label='V14.0 专属定制策略')
    ax1.plot(df['日期'], df['Base_Equity'], color='gray', ls='--', alpha=0.5, label='基准(持股不动)')
    ax1.set_title(f"{symbol} V14.0 智能环境感知回测", fontsize=22)
    ax1.legend(loc='upper left');
    ax1.grid(alpha=0.3)

    # 2. 仓位控制
    ax2.fill_between(df['日期'], df['Pos'], 0, color='skyblue', alpha=0.4, label='动态仓位')
    ax2.set_ylabel("持仓比例");
    ax2.set_ylim(0, 1.1);
    ax2.grid(alpha=0.2)

    # 3. 环境噪音识别指标
    ax3.plot(df['日期'], df['Avg_Shadow'], color='orange', label='10日平均上影线占比')
    ax3.axhline(y=0.4, color='red', ls=':', label='风险警戒线')
    ax3.set_ylabel("噪音指数");
    ax3.legend(loc='upper left');
    ax3.grid(alpha=0.2)

    plt.tight_layout();
    plt.show()

    # 打印最终战果
    mdd = ((df['Equity'] - df['Equity'].cummax()) / df['Equity'].cummax()).min()
    print(f"\n📊 最终战果报告 | {symbol}")
    print(f"● 期末资产: {df['Equity'].iloc[-1]:,.2f} | 累计收益: {((df['Equity'].iloc[-1] / 100000) - 1):.2%}")
    print(f"● 最大回撤: {mdd:.2%} | 策略胜率: {len(df[df['Strategy_Ret'] > 0]) / len(df[df['Pos'] > 0]):.2%}")


if __name__ == "__main__":
    code = input("输入适配的股票代码: ").strip()
    data = get_v14_data(code)
    if data is not None:
        data = engineer_v14(data)
        run_v14_engine(data, code)