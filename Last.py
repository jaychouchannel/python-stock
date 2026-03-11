import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import warnings

# 屏蔽无关警告
warnings.filterwarnings('ignore')

# --- 1. 环境与绘图配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def get_v13_5_data(symbol):
    print(f"\n[1/4] 正在连接数据中心，调取 {symbol} 行情...")
    try:
        # 使用后复权数据以保证实战价格计算的连续性
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", adjust="hfq")
        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()
        return df
    except Exception as e:
        print(f"❌ 数据提取失败: {e}");
        return None


def engineer_v13_5(df):
    print(f"[2/4] 正在计算核心指标 (MA/Vol/ATR)...")
    df = df.copy()
    df['Ret'] = df['收盘'].pct_change()

    # 保持 V13.0 经典因子
    df['MA5'] = df['收盘'].rolling(5).mean()
    df['MA20'] = df['收盘'].rolling(20).mean()
    df['MA60'] = df['收盘'].rolling(60).mean()

    # 成交量确认因子
    df['Vol_MA5'] = df['成交量'].rolling(5).mean()
    df['Vol_Ratio'] = df['成交量'] / df['Vol_MA5'].shift(1)

    # 趋势得分逻辑 (大环境感知)
    df['Trend_Score'] = 0.0
    df.loc[df['收盘'] > df['MA60'], 'Trend_Score'] = 1.0
    df.loc[(df['MA5'] > df['MA20']) & (df['Vol_Ratio'] > 1.5), 'Trend_Score'] = 0.3

    # ATR用于追踪止盈止损计算
    high_low = df['最高'] - df['最低']
    df['ATR'] = high_low.rolling(14).mean()

    # 预测目标：次日涨跌
    df['Target'] = (df['Ret'].shift(-1) > 0).astype(int)
    return df.dropna()


def run_v13_5_command(df, symbol, my_money):
    print(f"[3/4] AI 正在深度扫描历史规律并生成指令...")
    features = ['Vol_Ratio', 'Trend_Score']
    test_start = pd.to_datetime("2024-01-01")
    train = df[df['日期'] < test_start]
    test = df[df['日期'] >= test_start].copy()

    # 随机森林分类器 (固定种子 42)
    model = RandomForestClassifier(n_estimators=1000, max_depth=8, random_state=42)
    model.fit(train[features], train['Target'])
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    positions = []
    current_pos = 0.0
    highest_p = 0.0

    # 仿真回测逻辑
    for i in range(len(test)):
        row = test.iloc[i]
        price = row['收盘']
        if row['Prob'] > 0.55:
            target_pos = 1.0 if row['Trend_Score'] == 1.0 else 0.3
        else:
            target_pos = 0.0

        if current_pos > 0:
            highest_p = max(highest_p, price)
            if price < (highest_p - 1.5 * row['ATR']):
                target_pos = 0.0
        else:
            highest_p = price
        current_pos = target_pos
        positions.append(current_pos)

    test['Pos'] = positions
    test['Strategy_Ret'] = test['Pos'] * test['Ret'] - test['Pos'].diff().abs().fillna(0) * 0.0012
    test['Equity'] = (1 + test['Strategy_Ret']).cumprod() * 100000

    # --- 执行指令面板输出 ---
    last = test.iloc[-1]
    # 计算保护位（止损价）
    stop_p = highest_p - 1.5 * last['ATR']
    # 风险预估：基于当前价格到止损位的距离
    risk_rate = (last['收盘'] - stop_p) / last['收盘'] if last['Pos'] > 0 else 0
    potential_loss = my_money * last['Pos'] * risk_rate

    # 建议买入股数（100股整数倍）
    suggest_shares = int((my_money * last['Pos'] / last['收盘']) // 100 * 100)

    print("\n" + "════════════════════ 🚀 量化策略指挥部 (V13.5) ════════════════════")
    print(f"【基本信息】 标的代码: {symbol} | 当前收盘价: {last['收盘']:.2f} 元")
    print(
        f"【核心指标】 AI 信心值: {last['Prob']:.2%} | 趋势得分: {last['Trend_Score']} | 成交倍率: {last['Vol_Ratio']:.2f}")
    print(f"【仓位建议】 目标持仓比例: {last['Pos'] * 100}%")

    print("──────────────────────────────────────────────────────────────────")
    if last['Pos'] > 0:
        print(f"🔥 【买入/持仓指令】")
        print(f"👉 针对您 {my_money:,.2f} 元本金，建议下单: {suggest_shares} 股")
        print(f"👉 移动保护位: {stop_p:.2f} 元 (跌破此价请务必清仓)")
        print(f"👉 风险压力测试: 若触发止损，预估损失金额: {potential_loss:.2f} 元")
    else:
        print(f"💤 【空仓休眠指令】")
        print(f"👉 原因: AI 信心指数低于门槛或处于风险区，建议观望。")

    total_ret = (test['Equity'].iloc[-1] / 100000) - 1
    mdd = ((test['Equity'] - test['Equity'].cummax()) / test['Equity'].cummax()).min()
    print("──────────────────────────────────────────────────────────────────")
    print(f"【回测表现】 策略累计收益: {total_ret:.2%}")
    print("══════════════════════════════════════════════════════════════════\n")

    # 绘制净值图
    plt.figure(figsize=(12, 6))
    plt.plot(test['日期'], test['Equity'], color='#007acc', lw=2, label='策略净值 (V13.5)')
    plt.axhline(y=100000, color='gray', linestyle='--', alpha=0.5)
    plt.title(f"{symbol} 策略分析（基于 10w 初始回测）", fontsize=14)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend()
    plt.show()


# --- 程序入口 ---
if __name__ == "__main__":
    # 1. 输入股票代码
    code = input("1. 请输入股票代码 (如 601868): ").strip()
    if len(code) < 6:
        code = code.zfill(6)

    # 2. 输入实盘本金
    try:
        user_capital = float(input("2. 请输入您的实盘总本金 (元): ").strip())
    except ValueError:
        print("⚠️ 输入格式不正确，默认按 10000 元计算")
        user_capital = 10000.0

    # 3. 运行引擎
    raw_data = get_v13_5_data(code)
    if raw_data is not None:
        processed_data = engineer_v13_5(raw_data)
        run_v13_5_command(processed_data, code, my_money=user_capital)