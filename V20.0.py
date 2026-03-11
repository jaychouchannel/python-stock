import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import datetime
import logging

# --- 1. 环境配置 ---
# 中文显示配置
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 日志配置（记录策略运行过程，便于排查问题）
logging.basicConfig(
    filename=f"stock_strategy_{datetime.datetime.now().strftime('%Y%m%d')}.log",
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'  # 解决中文日志乱码
)


def get_v13_data(symbol):
    """
    获取股票后复权日线数据
    :param symbol: 股票代码（如601868）
    :return: 清洗后的日线DataFrame
    """
    print(f"\n[1/5] 正在提取 {symbol} 深度行情并计算成交量因子...")
    logging.info(f"开始提取 {symbol} 数据，起始日期20230101")
    try:
        # 获取后复权数据
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", adjust="hfq")
        if df.empty:
            logging.error(f"{symbol} 数据为空，无行情数据")
            print(f"❌ {symbol} 无可用行情数据")
            return None

        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()
        logging.info(f"{symbol} 数据提取成功，共{len(df)}条日线数据")
        return df
    except Exception as e:
        logging.error(f"{symbol} 数据抓取失败: {str(e)}")
        print(f"❌ 抓取失败: {e}")
        return None


def engineer_v13(df):
    """
    特征工程：计算均线、成交量因子、ATR、RSI、趋势得分等核心特征
    优化点：处理除零错误、极端值、NaN填充，保证特征鲁棒性
    """
    df = df.copy()
    # 日收益率
    df['Ret'] = df['收盘'].pct_change()

    # 均线系统
    df['MA5'] = df['收盘'].rolling(5).mean()
    df['MA20'] = df['收盘'].rolling(20).mean()
    df['MA60'] = df['收盘'].rolling(60).mean()

    # 成交量倍率：识别主力进场（处理除零+极端值）
    df['Vol_MA5'] = df['成交量'].rolling(5).mean()
    df['Vol_Ratio'] = df['成交量'] / df['Vol_MA5'].shift(1)
    df['Vol_Ratio'] = df['Vol_Ratio'].replace([np.inf, -np.inf], np.nan)  # 处理除零错误
    df['Vol_Ratio'] = df['Vol_Ratio'].clip(0, 10)  # 限制极端值（成交量最多放大10倍）

    # 趋势得分（初始化浮点型）
    df['Trend_Score'] = 0.0
    # 1.0 代表大趋势确认（股价在60日均线上）
    df.loc[df['收盘'] > df['MA60'], 'Trend_Score'] = 1.0
    # 0.3 代表侦察兵信号（5日线金叉20日线 + 成交量放大1.5倍以上）
    df.loc[(df['MA5'] > df['MA20']) & (df['Vol_Ratio'] > 1.5) & (df['收盘'] <= df['MA60']), 'Trend_Score'] = 0.3

    # ATR（平均真实波幅）：用于止盈止损
    high_low = df['最高'] - df['最低']
    high_close = (df['最高'] - df['收盘'].shift()).abs()
    low_close = (df['最低'] - df['收盘'].shift()).abs()
    df['ATR'] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1).rolling(14).mean()
    # 修复：兼容pandas 2.0+，替换fillna(method='bfill')为bfill()
    df['ATR'] = df['ATR'].bfill()  # 向后填充NaN值（补全初始ATR的NaN）

    # RSI（相对强弱指数）：动能指标（处理loss=0的情况）
    delta = df['收盘'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    loss = loss.replace(0, 1e-6)  # 避免除零错误
    df['RSI'] = 100 - (100 / (1 + gain / loss))
    df['RSI'] = df['RSI'].clip(0, 100)  # RSI取值范围限制在0-100

    # 预测目标：明日是否上涨（1=涨，0=跌）
    df['Target'] = (df['Ret'].shift(-1) > 0).astype(int)

    # 删除含NaN的行（保证模型输入干净）
    df_clean = df.dropna()
    logging.info(f"特征工程完成，有效数据行数：{len(df_clean)}")
    return df_clean


def run_v13_engine(df, symbol):
    """
    模型训练 + 回测引擎
    优化点：交叉验证优化模型参数、增加止损、分批建仓、仓位限制
    """
    # 核心特征集
    features = ['RSI', 'Vol_Ratio', 'Trend_Score']
    # 划分训练集（2023年）和测试集（2024年至今）
    test_start = pd.to_datetime("2024-01-01")
    train = df[df['日期'] < test_start]
    test = df[df['日期'] >= test_start].copy()

    if len(train) < 100 or len(test) < 50:
        logging.error(f"{symbol} 训练/测试数据量不足（训练{len(train)}条，测试{len(test)}条）")
        print(f"❌ 数据量不足，训练集需至少100条，测试集需至少50条")
        return

    # 交叉验证优化随机森林参数（替代固定参数）
    print(f"\n[2/5] 正在优化 {symbol} 模型参数...")
    param_grid = {'n_estimators': [500, 1000], 'max_depth': [6, 8, 10]}
    grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, n_jobs=-1)
    grid.fit(train[features], train['Target'])
    best_params = grid.best_params_
    logging.info(f"{symbol} 最优模型参数：{best_params}")
    print(f"✅ 最优参数：{best_params}")

    # 训练最优模型
    model = RandomForestClassifier(**best_params, random_state=42)
    model.fit(train[features], train['Target'])
    # 预测上涨概率
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    # --- 核心交易仿真：止盈+止损+风险控制 ---
    print(f"\n[3/5] 正在回测 {symbol} 策略表现...")
    positions = []
    current_pos = 0.0  # 当前仓位
    highest_price_since_entry = 0.0  # 持仓后最高价
    entry_price = 0.0  # 建仓价格
    # 风险控制参数
    max_single_loss = 0.02  # 单笔最大亏损2%
    max_pos = 0.8  # 最大仓位80%（避免满仓风险）

    for i in range(len(test)):
        row = test.iloc[i]
        price = row['收盘']
        atr = row['ATR']

        # 初始目标仓位逻辑（分批建仓）
        target_pos = 0.0
        if row['Prob'] > 0.55:  # 提高准入门槛，降低假信号
            if row['Trend_Score'] == 1.0:
                target_pos = max_pos  # 大趋势持仓（最高80%）
            elif row['Trend_Score'] == 0.3:
                target_pos = 0.3  # 先遣试探（30%仓位）
        elif row['Prob'] > 0.5:
            target_pos = current_pos  # 概率回落但不立即平仓，减少频繁交易

        # 止盈止损逻辑
        if current_pos > 0:
            highest_price_since_entry = max(highest_price_since_entry, price)
            # 追踪止盈：从持仓后最高点跌1.5倍ATR，强制平仓锁利
            if price < (highest_price_since_entry - 1.5 * atr):
                target_pos = 0.0
                logging.info(f"{row['日期']} {symbol} 触发止盈，平仓价格：{price:.2f}")
            # 止损：建仓后亏损超过2% 或 2倍ATR，强制止损
            loss_rate = (price - entry_price) / entry_price
            if loss_rate < -max_single_loss or price < (entry_price - 2 * atr):
                target_pos = 0.0
                logging.info(f"{row['日期']} {symbol} 触发止损，平仓价格：{price:.2f}，亏损率：{loss_rate:.2%}")
        else:
            highest_price_since_entry = price
            entry_price = price  # 重置建仓价格

        # 仓位限制（不超过最大仓位）
        target_pos = min(target_pos, max_pos)
        current_pos = target_pos
        positions.append(current_pos)

    test['Pos'] = positions
    # 计算策略收益（考虑0.12%交易成本：印花税+佣金）
    test['Strategy_Ret'] = test['Pos'] * test['Ret'] - test['Pos'].diff().abs().fillna(0) * 0.0012
    # 策略净值（初始本金10万元）
    test['Equity'] = (1 + test['Strategy_Ret']).cumprod() * 100000
    # 基准净值（买入持有）
    test['Base_Equity'] = (1 + test['Ret']).cumprod() * 100000

    # 绘制回测结果
    plot_v13_results(test, symbol)


def plot_v13_results(df, symbol):
    """
    可视化回测结果：净值曲线 + 仓位曲线
    """
    print(f"\n[4/5] 正在生成 {symbol} 回测报告...")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [3, 1]})

    # 1. 净值曲线图
    ax1.plot(df['日期'], df['Equity'], color='#E31A1C', lw=3, label='V13.0 (追踪止盈+止损+成交量确认)')
    ax1.plot(df['日期'], df['Base_Equity'], color='gray', ls='--', alpha=0.5, label='基准（买入持有）')
    ax1.set_title(f"{symbol} V13.0 策略回测结果", fontsize=20, pad=20)
    ax1.set_ylabel("账户净值（元）", fontsize=12)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.grid(alpha=0.3)

    # 2. 仓位状态图
    ax2.fill_between(df['日期'], df['Pos'], 0, color='skyblue', alpha=0.5, label='实时动态仓位')
    ax2.set_ylabel("持仓比例", fontsize=12)
    ax2.set_xlabel("日期", fontsize=12)
    ax2.set_ylim(0, 1.1)
    ax2.legend(loc='upper left', fontsize=12)
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(f"{symbol}_strategy_result_{datetime.datetime.now().strftime('%Y%m%d')}.png", dpi=150)
    plt.show()

    # 核心归因报告
    final_equity = df['Equity'].iloc[-1]
    base_equity = df['Base_Equity'].iloc[-1]
    # 夏普比率（年化，无风险利率按0计算）
    strategy_ret_mean = df['Strategy_Ret'].mean()
    strategy_ret_std = df['Strategy_Ret'].std()
    sharpe = (strategy_ret_mean / strategy_ret_std) * np.sqrt(252) if strategy_ret_std != 0 else 0
    # 最大回撤
    equity_cummax = df['Equity'].cummax()
    mdd = ((df['Equity'] - equity_cummax) / equity_cummax).min()
    # 胜率（盈利交易次数/总交易次数）
    trade_signals = df['Pos'].diff().fillna(0)
    trade_count = len(trade_signals[trade_signals != 0]) // 2  # 开仓+平仓算一次交易
    win_count = len(df[df['Strategy_Ret'] > 0]) if trade_count > 0 else 0
    win_rate = win_count / len(df) if len(df) > 0 else 0

    # 打印报告
    print(f"\n" + "=" * 60)
    print(f"📊 {symbol} V13.0 策略回测报告 | 测试周期：{df['日期'].min().date()} 至 {df['日期'].max().date()}")
    print(f"=" * 60)
    print(f"● 初始本金：100,000.00 元")
    print(f"● 策略最终资产：{final_equity:,.2f} 元 | 基准最终资产：{base_equity:,.2f} 元")
    print(f"● 策略累计收益率：{((final_equity / 100000) - 1):.2%} | 基准收益率：{((base_equity / 100000) - 1):.2%}")
    print(f"● 夏普比率：{sharpe:.4f}（>1为合格，>2为优秀）")
    print(f"● 最大回撤：{mdd:.2%}（越小越好）")
    print(f"● 策略胜率：{win_rate:.2%}")
    print(f"● 总交易次数：{trade_count} 次")
    print(f"● 当前持仓状态：{'持仓中' if df['Pos'].iloc[-1] > 0 else '空仓观望'}")
    print("=" * 60 + "\n")
    logging.info(f"{symbol} 回测完成，最终净值：{final_equity:.2f}，夏普比率：{sharpe:.4f}，最大回撤：{mdd:.2%}")


# --- 启动函数 ---
if __name__ == "__main__":
    print("=" * 60)
    print("📈 股票量化策略 V13.0（优化版）")
    print("🔧 核心改进：数据鲁棒性+参数优化+止损+风险控制")
    print("=" * 60)
    stock_code = input("\n请输入要测试的股票代码（如 601868 或 600519）: ").strip()

    # 数据获取
    data = get_v13_data(stock_code)
    if data is not None:
        # 特征工程
        data = engineer_v13(data)
        # 模型训练+回测
        run_v13_engine(data, stock_code)
        print("[5/5] 策略回测完成！结果已保存至日志文件和图片。")
    else:
        print("❌ 策略运行失败，请检查股票代码或网络连接。")