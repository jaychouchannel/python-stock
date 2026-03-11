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


def get_combined_data(symbol):
    today = datetime.datetime.now().strftime('%Y%m%d')
    start_date = "20230101"
    print(f"\n[1/4] 正在抓取数据：{symbol} 与 上证指数...")
    try:
        # 获取个股数据
        df_stock = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date=start_date, end_date=today,
                                      adjust="hfq")
        # 获取上证指数数据 (代码: 000001)
        df_index = ak.stock_zh_index_daily(symbol="sh000001")

        # 统一日期格式并合并
        df_stock['日期'] = pd.to_datetime(df_stock['日期'])
        df_index['date'] = pd.to_datetime(df_index['date'])

        # 将大盘涨跌幅合并到个股表中
        df_index['Index_Ret'] = df_index['close'].pct_change()
        df = pd.merge(df_stock, df_index[['date', 'Index_Ret']], left_on='日期', right_on='date', how='left')
        return df
    except Exception as e:
        print(f"❌ 数据合并失败: {e}")
        return None


def engineer_features_v4(df):
    """特征工程 V4：加入大盘因子"""
    print(f"[2/4] 正在注入个股特征与大盘背景因子...")
    df['Return'] = df['收盘'].pct_change()

    # 个股历史特征
    df['Lag_Ret_1'] = df['Return'].shift(1)
    df['Lag_Turnover_1'] = df['换手率'].shift(1)

    # 大盘历史特征 (AI 现在知道大盘昨天表现如何)
    df['Index_Lag_Ret_1'] = df['Index_Ret'].shift(1)

    # 趋势指标：MACD
    exp1 = df['收盘'].ewm(span=12, adjust=False).mean()
    exp2 = df['收盘'].ewm(span=26, adjust=False).mean()
    df['MACD_Hist'] = (exp1 - exp2) - (exp1 - exp2).ewm(span=9, adjust=False).mean()

    # 波动指标：ATR
    hl = df['最高'] - df['最低']
    hc = np.abs(df['最高'] - df['收盘'].shift())
    lc = np.abs(df['最低'] - df['收盘'].shift())
    df['ATR'] = pd.concat([hl, hc, lc], axis=1).max(axis=1).rolling(14).mean()

    # 预测目标
    df['Target'] = (df['Return'].shift(-1) > 0).astype(int)
    return df


def train_and_plot_v4(df, symbol):
    print(f"[3/4] AI 正在学习：大盘环境下个股的生存规律...")

    # 这里的特征列表包含了大盘因子 Index_Lag_Ret_1
    feature_map = {
        'Lag_Ret_1': '个股昨日涨幅',
        'Lag_Turnover_1': '个股昨日热度',
        'Index_Lag_Ret_1': '大盘昨日涨幅',
        'MACD_Hist': '个股趋势动能',
    }
    features = list(feature_map.keys())

    df_ai = df[features + ['Target', '收盘', 'ATR', '日期']].dropna()
    split = int(len(df_ai) * 0.8)
    train, test = df_ai.iloc[:split], df_ai.iloc[split:]

    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
    model.fit(train[features], train['Target'])

    # 计算权重并翻译
    importances = model.feature_importances_
    feature_weights = sorted([(feature_map[f], w) for f, w in zip(features, importances)], key=lambda x: x[1],
                             reverse=True)

    # 预测与结果生成
    latest_data = df_ai.tail(1)
    pred = model.predict(latest_data[features])[0]
    curr_price = latest_data['收盘'].values[0]
    curr_atr = latest_data['ATR'].values[0]

    # 打印结果
    print("\n" + "=" * 50)
    print(f"📊 V4.0 全局视野报告 | 代码: {symbol}")
    print(f"🎯 综合胜率: {accuracy_score(test['Target'], model.predict(test[features])):.2%}")
    print(f"🧠 AI 第一权重指标: {feature_weights[0][0]}")
    print(f"🔮 预测方向: {'上涨' if pred == 1 else '下跌'}")
    print("=" * 50)

    # 调用绘图（沿用之前的绘图函数逻辑，仅增加大盘相关信息展示）
    plot_v4(df_ai, symbol, feature_weights, pred, curr_price, curr_atr)


def plot_v4(df_ai, symbol, feature_weights, pred, curr_price, curr_atr):
    plot_df = df_ai.tail(60)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={'width_ratios': [2, 1]})

    # 左图：K线走势
    ax1.plot(range(len(plot_df)), plot_df['收盘'], color='black', label='个股收盘价', linewidth=1.5)
    ax1.set_title(f"股票 {symbol} 结合大盘背景分析", fontsize=15)

    if pred == 1:
        buy_p = curr_price - 0.2 * curr_atr
        ax1.axhline(buy_p, color='blue', linestyle='--', label=f'建议买入:{buy_p:.2f}')
        ax1.fill_between(range(len(plot_df)), buy_p, buy_p + 1.5 * curr_atr, color='green', alpha=0.1)

    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    # 右图：决策权重
    names = [x[0] for x in feature_weights]
    vals = [x[1] for x in feature_weights]
    ax2.barh(names[::-1], vals[::-1], color='orange')  # 换个颜色代表升级
    ax2.set_title("AI 决策权重 (含大盘因子)", fontsize=12)

    save_path = f"{symbol}_V4分析_{datetime.datetime.now().strftime('%m%d_%H%M')}.png"
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"💾 报告已自动保存至当前文件夹。")
    plt.show()


if __name__ == "__main__":
    user_input = input("请输入测试代码 (如 002575): ").strip()
    if user_input:
        data = get_combined_data(user_input)
        if data is not None:
            data = engineer_features_v4(data)
            train_and_plot_v4(data, user_input)