import os
import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import datetime

# --- 1. 环境与中文字体配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
os.environ['NO_PROXY'] = '*'
os.environ['HTTP_PROXY'] = ""
os.environ['HTTPS_PROXY'] = ""


def get_stock_data(symbol):
    today = datetime.datetime.now().strftime('%Y%m%d')
    print(f"\n[1/4] 正在获取 {symbol} 的数据...")
    try:
        # 增加数据长度，确保计算指标更准
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", end_date=today, adjust="hfq")
        return df
    except Exception as e:
        print(f"❌ 数据获取失败: {e}")
        return None


def engineer_features(df):
    """特征工程：将原始行情转化为 AI 指标"""
    print(f"[2/4] 正在计算技术指标（MACD, RSI, ATR）...")
    df['Return'] = df['收盘'].pct_change()

    # 历史涨跌幅与换手率
    for i in range(1, 4):
        df[f'Lag_Ret_{i}'] = df['Return'].shift(i)
        df[f'Lag_Turnover_{i}'] = df['换手率'].shift(i)

    # 趋势指标 MACD
    exp1 = df['收盘'].ewm(span=12, adjust=False).mean()
    exp2 = df['收盘'].ewm(span=26, adjust=False).mean()
    df['MACD_Hist'] = (exp1 - exp2) - (exp1 - exp2).ewm(span=9, adjust=False).mean()

    # 波动指标 ATR
    hl = df['最高'] - df['最低']
    hc = np.abs(df['最高'] - df['收盘'].shift())
    lc = np.abs(df['最低'] - df['收盘'].shift())
    df['ATR'] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean()

    # 动量：站稳10日线
    df['MA10'] = df['收盘'].rolling(window=10).mean()
    df['Above_MA10'] = (df['收盘'] > df['MA10']).astype(int)

    # 目标：次日上涨
    df['Target'] = (df['Return'].shift(-1) > 0).astype(int)
    return df


def train_evaluate_plot(df, symbol):
    print(f"[3/4] AI 引擎正在解析数据关联性...")

    # 建立中文映射表
    feature_map = {
        'Lag_Ret_1': '昨日涨幅',
        'Lag_Ret_2': '前日涨幅',
        'Lag_Ret_3': '大前日涨幅',
        'Lag_Turnover_1': '昨日成交热度',
        'Lag_Turnover_2': '前日成交热度',
        'MACD_Hist': '趋势动能(MACD)',
        'Above_MA10': '站稳10日线'
    }
    features = list(feature_map.keys())

    df_ai = df[features + ['Target', '收盘', 'ATR', '日期']].dropna()
    split = int(len(df_ai) * 0.8)
    train, test = df_ai.iloc[:split], df_ai.iloc[split:]

    # 模型训练
    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    model.fit(train[features], train['Target'])

    # --- 核心修正点：先计算权重，再使用 ---
    importances = model.feature_importances_
    # 组合成 (中文名, 权重) 的形式
    feature_weights = []
    for f, w in zip(features, importances):
        feature_weights.append((feature_map[f], w))
    # 按权重排序
    feature_weights = sorted(feature_weights, key=lambda x: x[1], reverse=True)

    # 预测下一日
    latest_data = df_ai.tail(1)
    pred = model.predict(latest_data[features])[0]
    curr_price = latest_data['收盘'].values[0]
    curr_atr = latest_data['ATR'].values[0]

    # 打印简报
    print("\n" + "=" * 50)
    print(f"📊 {symbol} 量化简报 | 胜率: {accuracy_score(test['Target'], model.predict(test[features])):.2%}")
    print(f"🧠 AI 核心决策依据: {feature_weights[0][0]}")
    print(f"🔮 预测方向: {'上涨' if pred == 1 else '下跌'}")
    print("=" * 50)

    # 调用绘图
    print(f"[4/4] 正在生成可视化图表并保存...")
    plot_analysis(df_ai, symbol, feature_weights, pred, curr_price, curr_atr)


def plot_analysis(df_ai, symbol, feature_weights, pred, curr_price, curr_atr):
    plot_df = df_ai.tail(60)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={'width_ratios': [2, 1]})

    # 左图：K线走势
    ax1.plot(range(len(plot_df)), plot_df['收盘'], color='black', label='收盘价', linewidth=1.5)
    ax1.set_title(f"股票 {symbol} 近60日趋势及策略", fontsize=15)

    if pred == 1:
        buy_p = curr_price - 0.2 * curr_atr
        ax1.axhline(buy_p, color='blue', linestyle='--', label=f'建议埋伏价:{buy_p:.2f}')
        ax1.fill_between(range(len(plot_df)), buy_p, buy_p + 1.5 * curr_atr, color='green', alpha=0.1)

    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    # 右图：决策权重（全中文）
    names = [x[0] for x in feature_weights]
    vals = [x[1] for x in feature_weights]
    ax2.barh(names[::-1], vals[::-1], color='skyblue')
    ax2.set_title("AI 决策参考指标权重", fontsize=12)

    # --- 保存图片 ---
    save_path = f"{symbol}_分析报告_{datetime.datetime.now().strftime('%m%d_%H%M')}.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"💾 图表已保存至: {os.path.abspath(save_path)}")
    plt.show()


if __name__ == "__main__":
    user_input = input("请输入股票代码: ").strip()
    if user_input:
        data = get_stock_data(user_input)
        if data is not None:
            data = engineer_features(data)
            train_evaluate_plot(data, user_input)