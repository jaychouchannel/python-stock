import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import datetime
import os

# --- 1. 基础环境配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def get_market_data(symbol):
    print(f"\n[1/4] 正在获取多维数据 (代码: {symbol})...")
    today = datetime.datetime.now().strftime('%Y%m%d')
    try:
        # 个股数据
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", end_date=today, adjust="hfq")
        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()

        # 大盘数据 (强力查表映射)
        try:
            df_index = ak.stock_zh_index_daily(symbol="sh000001")
            df_index['date'] = pd.to_datetime(df_index['date']).dt.normalize()
            idx_map = df_index.set_index('date')['close'].pct_change()
            df['大盘昨日表现'] = df['日期'].map(idx_map).shift(1)
        except:
            df['大盘昨日表现'] = 0

            # 周线数据 (长线趋势)
        df_temp = df.set_index('日期')
        weekly_map = df_temp['收盘'].resample('W').last().pct_change().shift(1)
        df['长线周趋势'] = df['日期'].map(weekly_map)

        # 缺失值填充
        df['长线周趋势'] = df['长线周趋势'].ffill().fillna(0)
        df['大盘昨日表现'] = df['大盘昨日表现'].ffill().fillna(0)
        return df
    except Exception as e:
        print(f"❌ 数据抓取异常: {e}")
        return None


def run_ai_strategy_v6(df, symbol):
    print(f"[2/4] AI 逻辑建模中...")
    df['Return'] = df['收盘'].pct_change()

    # 构建 5 大核心中文因子
    df['个股昨日涨跌'] = df['Return'].shift(1)
    df['个股昨日人气'] = df['换手率'].shift(1)
    df['大盘昨日表现'] = df['大盘昨日表现']
    df['长线周趋势'] = df['长线周趋势']
    df['趋势动能指标'] = df['收盘'].ewm(span=12).mean() - df['收盘'].ewm(span=26).mean()

    # 波动率计算
    df['ATR'] = (df['最高'] - df['最低']).rolling(14).mean()
    # 目标：次日是否上涨
    df['Target'] = (df['Return'].shift(-1) > 0).astype(int)

    features = ['个股昨日涨跌', '个股昨日人气', '大盘昨日表现', '长线周趋势', '趋势动能指标']
    df_ai = df.dropna(subset=features + ['Target'])

    # 划分数据集
    split = int(len(df_ai) * 0.8)
    train, test = df_ai.iloc[:split], df_ai.iloc[split:]

    # 训练模型
    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    model.fit(train[features], train['Target'])

    # --- 核心数据计算 ---
    test_acc = accuracy_score(test['Target'], model.predict(test[features]))  # 历史回测胜率
    latest = df_ai.tail(1)
    prob = model.predict_proba(latest[features])[0][1]  # 获取上涨的概率
    pred = 1 if prob > 0.5 else 0

    curr_price = latest['收盘'].values[0]
    curr_atr = latest['ATR'].values[0]

    # 挂单价与风控位
    buy_price = curr_price - 0.2 * curr_atr
    stop_loss = curr_price - 1.2 * curr_atr
    take_profit = curr_price + 1.8 * curr_atr

    # --- 3. 终端打印 (直观指令) ---
    print("\n" + "=" * 60)
    print(f"🚩 AI 操盘手指令集 | 股票代码: {symbol}")
    print(f"📊 历史回测胜率: {test_acc:.2%}")
    print(f"🔮 明日上涨概率: {prob:.2%} ({'值得进场' if prob > 0.55 else '建议观望'})")
    print("-" * 60)
    if pred == 1:
        print(f"✅ 操作建议：【建议挂单买入】")
        print(f"🎯 理想挂单价：{buy_price:.2f} (当前价: {curr_price:.2f})")
        print(f"🛡️ 止损参考位：{stop_loss:.2f}")
        print(f"💰 止盈目标位：{take_profit:.2f}")
    else:
        print(f"❌ 操作建议：【空仓观望】")
        print(f"📝 理由：模型预测上涨动能不足，概率仅为 {prob:.2%}")
    print("=" * 60 + "\n")

    # --- 4. 可视化图表 ---
    plot_simple_v6(df_ai, symbol, model, features, pred, buy_price)


def plot_simple_v6(df_ai, symbol, model, features, pred, buy_price):
    plot_df = df_ai.tail(60)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={'width_ratios': [2, 1]})

    # 左图：价格趋势
    ax1.plot(range(len(plot_df)), plot_df['收盘'], color='black', label='收盘价', linewidth=1.5)
    ax1.set_title(f"[{symbol}] 近 60 日趋势及 AI 埋伏点", fontsize=14)
    if pred == 1:
        ax1.axhline(buy_price, color='red', linestyle='--', label=f'建议买入: {buy_price:.2f}')
    ax1.legend()
    ax1.grid(alpha=0.2)

    # 右图：决策因子重要性
    importances = model.feature_importances_
    indices = np.argsort(importances)
    ax2.barh([features[i] for i in indices], importances[indices], color='steelblue')
    ax2.set_title("AI 为什么这么想？(因子权重)", fontsize=12)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    code = input("请输入股票代码: ").strip()
    data = get_market_data(code)
    if data is not None:
        run_ai_strategy_v6(data, code)