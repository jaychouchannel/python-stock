import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import datetime

# --- 1. 深度环境配置 ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def get_pro_data(symbol):
    print(f"\n[1/5] 正在调取 {symbol} 全量历史档案...")
    today = datetime.datetime.now().strftime('%Y%m%d')
    try:
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", end_date=today, adjust="hfq")
        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()

        # 大盘因子 (稳定性映射)
        df_index = ak.stock_zh_index_daily(symbol="sh000001")
        df_index['date'] = pd.to_datetime(df_index['date']).dt.normalize()
        idx_map = df_index.set_index('date')['close'].pct_change()
        df['大盘昨日表现'] = df['日期'].map(idx_map).shift(1)

        # 周线因子 (趋势映射)
        df_temp = df.set_index('日期')
        weekly_map = df_temp['收盘'].resample('W').last().pct_change().shift(1)
        df['长线周趋势'] = df['日期'].map(weekly_map).ffill().fillna(0)
        df['大盘昨日表现'] = df['大盘昨日表现'].ffill().fillna(0)

        return df
    except Exception as e:
        print(f"❌ 数据获取失败: {e}")
        return None


def run_mega_backtest_v8(df, symbol):
    print(f"[2/5] 因子挖掘：正在提取 5 大维度特征...")
    df['Return'] = df['收盘'].pct_change()
    df['个股昨日涨跌'] = df['Return'].shift(1)
    df['个股昨日人气'] = df['换手率'].shift(1)
    df['趋势动能'] = df['收盘'].ewm(span=12).mean() - df['收盘'].ewm(span=26).mean()

    features = ['个股昨日涨跌', '个股昨日人气', '大盘昨日表现', '长线周趋势', '趋势动能']
    df['Target'] = (df['Return'].shift(-1) > 0).astype(int)
    df_ai = df.dropna(subset=features + ['Target']).copy()

    # --- 3. 2024 实战模拟 ---
    test_start = pd.to_datetime("2024-01-01")
    train_df = df_ai[df_ai['日期'] < test_start]
    test_df = df_ai[df_ai['日期'] >= test_start].copy()

    if len(test_df) < 20:
        print("⚠️ 2024年后样本量太少，无法进行深度复盘。")
        return

    model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
    model.fit(train_df[features], train_df['Target'])

    # 概率与信号 (提高阈值到 0.55 以过滤噪音)
    test_df['Prob'] = model.predict_proba(test_df[features])[:, 1]
    test_df['Signal'] = (test_df['Prob'] > 0.55).astype(int)
    test_df['Strategy_Return'] = test_df['Signal'] * test_df['Return']

    # 账户净值计算 (初始 10 万)
    initial_cash = 100000
    test_df['Equity'] = initial_cash * (1 + test_df['Strategy_Return']).cumprod()
    test_df['Base_Equity'] = initial_cash * (1 + test_df['Return']).cumprod()

    # --- 4. 暴力指标输出 (你想要的详细分析) ---
    # 收益类
    total_ret = (test_df['Equity'].iloc[-1] / initial_cash) - 1
    base_ret = (test_df['Base_Equity'].iloc[-1] / initial_cash) - 1
    # 风险类
    rolling_max = test_df['Equity'].cummax()
    drawdowns = (test_df['Equity'] - rolling_max) / rolling_max
    max_dd = drawdowns.min()
    # 交易统计
    num_trades = test_df['Signal'].sum()
    win_days = len(test_df[(test_df['Signal'] == 1) & (test_df['Return'] > 0)])
    win_rate = win_days / num_trades if num_trades > 0 else 0
    # 盈亏比 (平均赚多少 / 平均亏多少)
    avg_gain = test_df[test_df['Strategy_Return'] > 0]['Strategy_Return'].mean()
    avg_loss = abs(test_df[test_df['Strategy_Return'] < 0]['Strategy_Return'].mean())
    profit_loss_ratio = avg_gain / avg_loss if avg_loss > 0 else 0
    # 夏普比率 (针对策略收益)
    sharpe = (test_df['Strategy_Return'].mean() / test_df['Strategy_Return'].std()) * np.sqrt(252) if test_df[
                                                                                                          'Strategy_Return'].std() != 0 else 0

    print("\n" + "🏮" * 30)
    print(f"  AI 量化复盘深度报告 - {symbol} (2024实战模拟)")
    print("🏮" * 30)
    print(f"【核心价值】")
    print(f"  > 账户期末净值: {test_df['Equity'].iloc[-1]:,.2f} 元")
    print(f"  > 累计净收益率: {total_ret:.2%}")
    print(f"  > 跑赢大盘表现: {total_ret - base_ret:.2%} (Alpha值)")
    print(f"\n【风险评估】")
    print(f"  > 最大回撤深度: {max_dd:.2%} (历史最惨烈波动)")
    print(f"  > 夏普比率 (Sharpe): {sharpe:.4f} {'(表现极其糟糕，建议优化因子)' if sharpe < 0 else '(表现正常/优秀)'}")
    print(f"  > 收益波动率: {test_df['Strategy_Return'].std() * np.sqrt(252):.2%} (年化风控水平)")
    print(f"\n【交易细节】")
    print(f"  > 模拟交易总天数: {num_trades} 天 / {len(test_df)} 总天数")
    print(f"  > 策略胜率: {win_rate:.2%}")
    print(f"  > 盈亏比: {profit_loss_ratio:.2f} (每亏 1 元能赚回 {profit_loss_ratio:.2f} 元)")
    print(f"\n【决策指令】")
    curr_prob = test_df['Prob'].iloc[-1]
    curr_price = test_df['收盘'].iloc[-1]
    print(f"  > 明日上涨信心指数: {curr_prob:.2%}")
    print(f"  > 最终操作指令: {'🔥 [买入/持股] 动能充足' if curr_prob > 0.55 else '❄️ [卖出/空仓] 动力不足'}")
    print("🏮" * 30 + "\n")

    # --- 5. 巨幅看板绘制 ---
    plot_mega_chart_v8(test_df, symbol, total_ret, max_dd, sharpe, drawdowns)


def plot_mega_chart_v8(df, symbol, tr, mdd, sp, dds):
    # 增加画布尺寸
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [3, 1]})

    # 子图1: 资金曲线
    ax1.plot(df['日期'], df['Equity'], label='AI 策略净值 (初始10万)', color='crimson', linewidth=3)
    ax1.plot(df['日期'], df['Base_Equity'], label='基准(买入持股不动)', color='darkgray', linestyle='--', alpha=0.7)
    ax1.set_title(f"{symbol} 策略全维度复盘看板 (总收益: {tr:.1%})", fontsize=22, pad=20)
    ax1.set_ylabel("账户资金 (元)", fontsize=14)
    ax1.fill_between(df['日期'], df['Equity'], 100000, color='crimson', alpha=0.05)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.grid(True, linestyle=':', alpha=0.6)

    # 子图2: 动态回撤图 (让你看清哪里在亏钱)
    ax2.fill_between(df['日期'], dds, 0, color='forestgreen', alpha=0.3, label='动态回撤幅度')
    ax2.plot(df['日期'], dds, color='forestgreen', linewidth=1)
    ax2.set_title("风险透视：策略动态回撤分布 (MaxDD: {:.1%})".format(mdd), fontsize=15)
    ax2.set_ylabel("回撤比例", fontsize=12)
    ax2.set_ylim(dds.min() * 1.2, 0.05)
    ax2.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    code = input("请输入要全维度复盘的股票代码: ").strip()
    data = get_pro_data(code)
    if data is not None:
        run_mega_backtest_v8(data, code)