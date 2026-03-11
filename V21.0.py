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


# 终端颜色配置（增强可读性）
class Color:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    RESET = '\033[0m'


# --- 新增：自动选股配置 ---
# 预设股票池（可自行修改，建议选活跃度高的标的）
STOCK_POOL = [
    "600519", "601868", "000858", "002594", "601318",
    "000333", "600036", "002415", "300750", "600887"
]
# 选股条件
SELECTION_CONDITIONS = {
    "min_prob": 0.5,  # 最低上涨概率
    "min_trend_score": 0.0,  # 最低趋势得分（>0即有趋势信号）
    "max_mdd": -0.3  # 最大回撤阈值（<-20%的股票剔除）
}


def get_v13_data(symbol):
    """
    获取股票后复权日线数据
    :param symbol: 股票代码（如601868）
    :return: 清洗后的日线DataFrame
    """
    print(f"\n{Color.BLUE}[1/5] 数据提取阶段 {Color.RESET}")
    print(f"{Color.BLUE}├─ 正在提取 {symbol} 2023年至今的后复权日线数据...{Color.RESET}")
    logging.info(f"开始提取 {symbol} 数据，起始日期20230101")
    try:
        # 获取后复权数据
        df = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20230101", adjust="hfq")
        if df.empty:
            logging.error(f"{symbol} 数据为空，无行情数据")
            print(f"{Color.RED}└─ ❌ {symbol} 无可用行情数据（可能代码错误/停牌）{Color.RESET}")
            return None

        df['日期'] = pd.to_datetime(df['日期']).dt.normalize()
        print(
            f"{Color.GREEN}└─ ✅ 数据提取成功 | 总数据量：{len(df)} 条 | 时间范围：{df['日期'].min().date()} 至 {df['日期'].max().date()}{Color.RESET}")
        logging.info(f"{symbol} 数据提取成功，共{len(df)}条日线数据")
        return df
    except Exception as e:
        logging.error(f"{symbol} 数据抓取失败: {str(e)}")
        print(f"{Color.RED}└─ ❌ 抓取失败：{e}（建议检查网络/akshare版本）{Color.RESET}")
        return None


def engineer_v13(df):
    """
    特征工程：计算均线、成交量因子、ATR、RSI、趋势得分等核心特征
    优化点：处理除零错误、极端值、NaN填充，保证特征鲁棒性
    """
    print(f"\n{Color.BLUE}[2/5] 特征工程阶段 {Color.RESET}")
    print(f"{Color.BLUE}├─ 正在计算核心技术指标（均线/成交量倍率/ATR/RSI）...{Color.RESET}")
    df = df.copy()

    # 1. 基础收益率
    df['Ret'] = df['收盘'].pct_change()

    # 2. 均线系统（趋势判断核心）
    df['MA5'] = df['收盘'].rolling(5).mean()  # 5日均线（短期趋势）
    df['MA20'] = df['收盘'].rolling(20).mean()  # 20日均线（中期趋势）
    df['MA60'] = df['收盘'].rolling(60).mean()  # 60日均线（长期趋势/生命线）

    # 3. 成交量倍率（主力资金判断）
    df['Vol_MA5'] = df['成交量'].rolling(5).mean()
    df['Vol_Ratio'] = df['成交量'] / df['Vol_MA5'].shift(1)
    df['Vol_Ratio'] = df['Vol_Ratio'].replace([np.inf, -np.inf], np.nan)  # 处理除零错误
    df['Vol_Ratio'] = df['Vol_Ratio'].clip(0, 10)  # 限制极端值（成交量最多放大10倍）

    # 4. 趋势得分（核心交易信号）
    df['Trend_Score'] = 0.0
    # 1.0 = 强趋势（股价在60日均线上，大资金进场信号）
    df.loc[df['收盘'] > df['MA60'], 'Trend_Score'] = 1.0
    # 0.3 = 弱趋势（5日线金叉20日线+成交量放大，试探性信号）
    df.loc[(df['MA5'] > df['MA20']) & (df['Vol_Ratio'] > 1.5) & (df['收盘'] <= df['MA60']), 'Trend_Score'] = 0.3

    # 5. ATR（平均真实波幅，止盈止损核心）
    high_low = df['最高'] - df['最低']
    high_close = (df['最高'] - df['收盘'].shift()).abs()
    low_close = (df['最低'] - df['收盘'].shift()).abs()
    df['ATR'] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1).rolling(14).mean()
    df['ATR'] = df['ATR'].bfill()  # 向后填充NaN（兼容pandas 2.0+）

    # 6. RSI（相对强弱指数，超买超卖判断）
    delta = df['收盘'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    loss = loss.replace(0, 1e-6)  # 避免除零错误
    df['RSI'] = 100 - (100 / (1 + gain / loss))
    df['RSI'] = df['RSI'].clip(0, 100)  # RSI取值范围0-100

    # 7. 预测目标（明日是否上涨）
    df['Target'] = (df['Ret'].shift(-1) > 0).astype(int)

    # 清洗无效数据
    df_clean = df.dropna()
    # 输出特征工程关键统计
    trend_1_count = len(df_clean[df_clean['Trend_Score'] == 1.0])
    trend_03_count = len(df_clean[df_clean['Trend_Score'] == 0.3])
    print(f"{Color.GREEN}├─ ✅ 特征计算完成 | 有效数据量：{len(df_clean)} 条（剔除NaN后）{Color.RESET}")
    print(f"{Color.GREEN}├─ 📊 趋势信号统计：{Color.RESET}")
    print(f"{Color.GREEN}│  ├─ 强趋势信号（Trend_Score=1.0）：{trend_1_count} 次{Color.RESET}")
    print(f"{Color.GREEN}│  └─ 弱趋势信号（Trend_Score=0.3）：{trend_03_count} 次{Color.RESET}")
    logging.info(f"特征工程完成，有效数据行数：{len(df_clean)} | 强趋势{trend_1_count}次 | 弱趋势{trend_03_count}次")
    return df_clean


def run_v13_engine(df, symbol, is_selection=False):
    """
    模型训练 + 回测引擎
    优化点：交叉验证优化模型参数、增加止损、分批建仓、仓位限制 + 终端详细日志
    :param is_selection: 是否为选股模式（True=仅计算选股指标，False=完整回测）
    """
    # 核心特征集（随机森林输入）
    features = ['RSI', 'Vol_Ratio', 'Trend_Score']
    # 划分训练集（2023年）和测试集（2024年至今）
    test_start = pd.to_datetime("2024-01-01")
    train = df[df['日期'] < test_start]
    test = df[df['日期'] >= test_start].copy()

    # 数据量校验
    if len(train) < 100 or len(test) < 50:
        logging.error(f"{symbol} 训练/测试数据量不足（训练{len(train)}条，测试{len(test)}条）")
        if not is_selection:
            print(f"\n{Color.RED}[3/5] 模型训练阶段 {Color.RESET}")
            print(
                f"{Color.RED}└─ ❌ 数据量不足 | 训练集需≥100条（当前{len(train)}）| 测试集需≥50条（当前{len(test)}）{Color.RESET}")
        return None

    # 模型参数优化
    if not is_selection:
        print(f"\n{Color.BLUE}[3/5] 模型训练阶段 {Color.RESET}")
        print(f"{Color.BLUE}├─ 训练集：2023年数据（{len(train)} 条）| 测试集：2024年至今（{len(test)} 条）{Color.RESET}")
        print(f"{Color.BLUE}├─ 正在网格搜索最优随机森林参数（n_estimators/max_depth）...{Color.RESET}")
    param_grid = {'n_estimators': [500, 1000], 'max_depth': [6, 8, 10]}
    grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, n_jobs=-1)
    grid.fit(train[features], train['Target'])
    best_params = grid.best_params_
    logging.info(f"{symbol} 最优模型参数：{best_params}")
    if not is_selection:
        print(f"{Color.GREEN}├─ ✅ 最优参数确定：{best_params}（兼顾准确率和泛化能力）{Color.RESET}")

    # 训练最优模型
    model = RandomForestClassifier(**best_params, random_state=42)
    model.fit(train[features], train['Target'])
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    # 选股模式：仅返回关键指标，不执行完整回测
    if is_selection:
        # 获取最新交易日数据
        latest_data = test.iloc[-1]
        # 计算最大回撤
        test['Equity'] = (1 + test['Ret']).cumprod()
        equity_cummax = test['Equity'].cummax()
        mdd = ((test['Equity'] - equity_cummax) / equity_cummax).min()
        # 返回选股所需指标
        return {
            "code": symbol,
            "latest_date": latest_data['日期'].date(),
            "latest_price": latest_data['收盘'],
            "prob": latest_data['Prob'],
            "trend_score": latest_data['Trend_Score'],
            "rsi": latest_data['RSI'],
            "vol_ratio": latest_data['Vol_Ratio'],
            "mdd": mdd,
            "test_acc": (model.predict(test[features]) == test['Target']).mean()
        }

    # 模型准确率统计
    train_acc = model.score(train[features], train['Target'])
    # 测试集预测准确率（仅参考，非实盘收益）
    test['Pred'] = model.predict(test[features])
    test_acc = (test['Pred'] == test['Target']).mean()
    print(f"{Color.GREEN}├─ 📊 模型准确率：训练集 {train_acc:.2%} | 测试集 {test_acc:.2%}{Color.RESET}")
    print(f"{Color.YELLOW}└─ ⚠️  注：测试集准确率≠实盘收益率，仅代表涨跌预测正确率{Color.RESET}")

    # --- 核心交易仿真：止盈+止损+风险控制（带详细日志） ---
    print(f"\n{Color.BLUE}[4/5] 策略回测阶段 {Color.RESET}")
    print(f"{Color.BLUE}├─ 风险控制参数：最大仓位80% | 单笔最大亏损2% | ATR止盈1.5倍 | ATR止损2倍{Color.RESET}")
    print(f"{Color.BLUE}├─ 正在逐笔模拟交易（共{len(test)} 个交易日）...{Color.RESET}")

    # 初始化回测变量
    positions = []
    current_pos = 0.0  # 当前仓位
    highest_price_since_entry = 0.0  # 持仓后最高价
    entry_price = 0.0  # 建仓价格
    trade_records = []  # 交易记录（用于统计）
    fee_total = 0.0  # 累计手续费
    max_win_trade = 0.0  # 单笔最大盈利
    max_loss_trade = 0.0  # 单笔最大亏损

    # 逐行回测
    for i in range(len(test)):
        row = test.iloc[i]
        date = row['日期'].date()
        price = row['收盘']
        atr = row['ATR']
        prob = row['Prob']
        trend_score = row['Trend_Score']
        target_pos = 0.0

        # 1. 初始仓位判断
        if prob > 0.55:  # 开仓门槛：上涨概率>55%
            if trend_score == 1.0:
                target_pos = 0.8  # 强趋势：80%仓位
            elif trend_score == 0.3:
                target_pos = 0.3  # 弱趋势：30%仓位
        elif prob > 0.5:
            target_pos = current_pos  # 概率回落但不立即平仓（减少频繁交易）

        # 2. 止盈止损逻辑
        trigger_reason = ""
        if current_pos > 0:
            highest_price_since_entry = max(highest_price_since_entry, price)
            # 追踪止盈触发
            if price < (highest_price_since_entry - 1.5 * atr):
                target_pos = 0.0
                trigger_reason = f"止盈（从高点{highest_price_since_entry:.2f}跌1.5倍ATR={1.5 * atr:.2f}）"
            # 止损触发
            loss_rate = (price - entry_price) / entry_price
            if loss_rate < -0.02 or price < (entry_price - 2 * atr):
                target_pos = 0.0
                trigger_reason = f"止损（亏损率{loss_rate:.2%} / 跌2倍ATR={2 * atr:.2f}）"
        else:
            highest_price_since_entry = price
            entry_price = price

        # 3. 仓位调整 & 交易记录
        if target_pos != current_pos:
            # 计算手续费（0.12%）
            fee = abs(target_pos - current_pos) * price * 100000 * 0.0012
            fee_total += fee
            # 记录交易
            if target_pos > current_pos:
                trade_type = "开仓"
                entry_price = price
                print(
                    f"{Color.CYAN}│  [{date}] {trade_type} | 价格：{price:.2f} | 仓位：{current_pos:.0%}→{target_pos:.0%} | 上涨概率：{prob:.2%} | 趋势得分：{trend_score}{Color.RESET}")
            else:
                trade_type = "平仓"
                # 计算单笔交易收益
                trade_return = (price - entry_price) / entry_price * current_pos * 100000 - fee
                if trade_return > max_win_trade:
                    max_win_trade = trade_return
                if trade_return < max_loss_trade:
                    max_loss_trade = trade_return
                trade_records.append({
                    'date': date,
                    'type': trade_type,
                    'entry_price': entry_price,
                    'exit_price': price,
                    'return': trade_return,
                    'reason': trigger_reason if trigger_reason else "信号消失（概率<55%）"
                })
                print(
                    f"{Color.CYAN}│  [{date}] {trade_type} | 价格：{price:.2f} | 仓位：{current_pos:.0%}→{target_pos:.0%} | 原因：{trigger_reason if trigger_reason else '信号消失（概率<55%）'}{Color.RESET}")

        # 4. 仓位限制
        target_pos = min(target_pos, 0.8)
        current_pos = target_pos
        positions.append(current_pos)

    # 计算策略收益
    test['Pos'] = positions
    test['Strategy_Ret'] = test['Pos'] * test['Ret'] - test['Pos'].diff().abs().fillna(0) * 0.0012
    test['Equity'] = (1 + test['Strategy_Ret']).cumprod() * 100000
    test['Base_Equity'] = (1 + test['Ret']).cumprod() * 100000

    # 输出交易统计
    total_trades = len(trade_records)
    win_trades = len([t for t in trade_records if t['return'] > 0])
    win_rate_trade = win_trades / total_trades if total_trades > 0 else 0
    avg_trade_return = np.mean([t['return'] for t in trade_records]) if total_trades > 0 else 0
    print(
        f"{Color.GREEN}├─ ✅ 回测完成 | 总交易次数：{total_trades} 次 | 盈利交易：{win_trades} 次 | 交易胜率：{win_rate_trade:.2%}{Color.RESET}")
    print(
        f"{Color.GREEN}├─ 📊 交易收益统计：单笔最大盈利 {max_win_trade:.2f} 元 | 单笔最大亏损 {max_loss_trade:.2f} 元 | 平均单笔收益 {avg_trade_return:.2f} 元{Color.RESET}")
    print(f"{Color.YELLOW}└─ ⚠️  累计手续费：{fee_total:.2f} 元（实际交易需考虑滑点）{Color.RESET}")

    # 绘制回测结果
    plot_v13_results(test, symbol)
    return test


def plot_v13_results(df, symbol):
    """
    可视化回测结果：净值曲线 + 仓位曲线
    """
    print(f"\n{Color.BLUE}[5/5] 结果输出阶段 {Color.RESET}")
    print(f"{Color.BLUE}├─ 正在生成净值曲线和仓位图...{Color.RESET}")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [3, 1]})

    # 1. 净值曲线图
    ax1.plot(df['日期'], df['Equity'], color='#E31A1C', lw=3, label='V13.0 策略（止盈+止损+成交量确认）')
    ax1.plot(df['日期'], df['Base_Equity'], color='gray', ls='--', alpha=0.5, label='基准（买入持有）')
    ax1.set_title(f"{symbol} V13.0 策略回测结果（2024年至今）", fontsize=20, pad=20)
    ax1.set_ylabel("账户净值（元）", fontsize=12)
    ax1.legend(loc='upper left', fontsize=12)
    ax1.grid(alpha=0.3)
    # 标注最大回撤点
    equity_cummax = df['Equity'].cummax()
    mdd_idx = ((df['Equity'] - equity_cummax) / equity_cummax).idxmin()
    ax1.scatter(df.loc[mdd_idx, '日期'], df.loc[mdd_idx, 'Equity'], color='red', s=100, label='最大回撤点')

    # 2. 仓位状态图
    ax2.fill_between(df['日期'], df['Pos'], 0, color='skyblue', alpha=0.5, label='实时动态仓位')
    ax2.set_ylabel("持仓比例", fontsize=12)
    ax2.set_xlabel("日期", fontsize=12)
    ax2.set_ylim(0, 1.1)
    ax2.legend(loc='upper left', fontsize=12)
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    save_path = f"{symbol}_strategy_result_{datetime.datetime.now().strftime('%Y%m%d')}.png"
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"{Color.GREEN}├─ ✅ 图表已保存至：{save_path}{Color.RESET}")

    # 核心归因报告（详细版）
    final_equity = df['Equity'].iloc[-1]
    base_equity = df['Base_Equity'].iloc[-1]
    strategy_return = (final_equity / 100000) - 1
    base_return = (base_equity / 100000) - 1
    # 夏普比率（年化，无风险利率0）
    strategy_ret_mean = df['Strategy_Ret'].mean()
    strategy_ret_std = df['Strategy_Ret'].std()
    sharpe = (strategy_ret_mean / strategy_ret_std) * np.sqrt(252) if strategy_ret_std != 0 else 0
    # 最大回撤
    equity_cummax = df['Equity'].cummax()
    mdd = ((df['Equity'] - equity_cummax) / equity_cummax).min()
    # 胜率（按交易日）
    win_days = len(df[df['Strategy_Ret'] > 0])
    total_days = len(df)
    win_rate_day = win_days / total_days if total_days > 0 else 0

    # 打印详细报告（带注释）
    print(f"\n{Color.PURPLE}=" * 80 + Color.RESET)
    print(f"{Color.PURPLE}📊 {symbol} V13.0 策略回测详细报告（2024年至今）{Color.RESET}")
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)
    print(f"{Color.CYAN}【基础信息】{Color.RESET}")
    print(f"├─ 初始本金：100,000.00 元")
    print(f"├─ 测试周期：{df['日期'].min().date()} 至 {df['日期'].max().date()}（共{len(df)} 个交易日）")
    print(f"└─ 交易成本：0.12%/次（印花税+佣金，贴近实际）")
    print(f"\n{Color.CYAN}【收益对比】{Color.RESET}")
    print(f"├─ 策略最终资产：{final_equity:,.2f} 元 | 累计收益率：{strategy_return:.2%}")
    print(f"├─ 基准（买入持有）：{base_equity:,.2f} 元 | 累计收益率：{base_return:.2%}")
    print(
        f"└─ 策略超额收益：{(strategy_return - base_return):.2%} {'（跑赢基准）' if strategy_return > base_return else '（跑输基准）'}")
    print(f"\n{Color.CYAN}【风险指标】{Color.RESET}")
    print(f"├─ 夏普比率：{sharpe:.4f} | 注释：>1=合格，>2=优秀，<0=策略不如存银行")
    print(f"├─ 最大回撤：{mdd:.2%} | 注释：回撤越小，策略越稳健（<20%为佳）")
    print(f"└─ 日胜率：{win_rate_day:.2%} | 注释：盈利交易日占比（>50%为佳）")
    print(f"\n{Color.CYAN}【交易行为】{Color.RESET}")
    trade_signals = df['Pos'].diff().fillna(0)
    total_trades = len(trade_signals[trade_signals != 0]) // 2
    print(f"├─ 总交易次数：{total_trades} 次 | 注释：次数越少，手续费损耗越小")
    print(f"├─ 平均持仓天数：{len(df) / total_trades:.1f} 天/次" if total_trades > 0 else "├─ 平均持仓天数：无交易")
    print(f"└─ 当前持仓状态：{Color.GREEN}持仓中（{df['Pos'].iloc[-1]:.0%}仓位）{Color.RESET}" if df['Pos'].iloc[
                                                                                                   -1] > 0 else f"└─ 当前持仓状态：{Color.RED}空仓观望{Color.RESET}")
    print(f"\n{Color.CYAN}【决策建议】{Color.RESET}")
    if strategy_return > 0 and sharpe > 1 and mdd > -0.2:
        print(f"├─ {Color.GREEN}✅ 策略表现良好：正收益+高夏普+低回撤，可小仓位实盘测试{Color.RESET}")
    elif strategy_return > 0 and sharpe < 0:
        print(f"├─ {Color.YELLOW}⚠️  策略有收益但风险高：夏普为负，收益靠运气，需优化参数{Color.RESET}")
    elif strategy_return < 0:
        print(f"├─ {Color.RED}❌ 策略亏损：建议调整开仓门槛（如Prob>0.6）或止盈止损参数{Color.RESET}")
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)

    # 日志记录最终结果
    logging.info(
        f"{symbol} 回测完成 | 最终净值：{final_equity:.2f} | 夏普：{sharpe:.4f} | 最大回撤：{mdd:.2%} | 收益率：{strategy_return:.2%}")
    print(f"\n{Color.GREEN}✅ 策略回测全部完成！日志文件已保存，图表已导出。{Color.RESET}")


# --- 新增：自动选股核心函数 ---
def auto_select_stocks():
    """
    自动选股：从股票池筛选满足条件的标的
    """
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)
    print(f"{Color.PURPLE}📈 自动选股模块（V13.0）{Color.RESET}")
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)
    print(f"{Color.BLUE}【选股配置】{Color.RESET}")
    print(f"├─ 股票池：{', '.join(STOCK_POOL)}（共{len(STOCK_POOL)}只标的）")
    print(
        f"├─ 选股条件：上涨概率≥{SELECTION_CONDITIONS['min_prob']:.0%} | 趋势得分>0 | 最大回撤≥{SELECTION_CONDITIONS['max_mdd']:.0%}")
    print(f"└─ 选股逻辑：随机森林预测+趋势评分+风险筛选{Color.RESET}")
    print(f"\n{Color.BLUE}【选股进度】{Color.RESET}")

    # 存储选股结果
    selection_results = []
    failed_stocks = []

    # 遍历股票池
    for idx, code in enumerate(STOCK_POOL, 1):
        print(f"{Color.BLUE}├─ [{idx}/{len(STOCK_POOL)}] 正在分析 {code}...{Color.RESET}")
        # 获取数据
        data = get_v13_data(code)
        if data is None:
            failed_stocks.append(code)
            continue
        # 特征工程
        data = engineer_v13(data)
        if data is None or len(data) < 150:  # 数据量不足跳过
            failed_stocks.append(code)
            continue
        # 计算选股指标（选股模式，不执行完整回测）
        stock_info = run_v13_engine(data, code, is_selection=True)
        if stock_info is None:
            failed_stocks.append(code)
            continue
        # 筛选满足条件的标的
        if (stock_info['prob'] >= SELECTION_CONDITIONS['min_prob'] and
                stock_info['trend_score'] > SELECTION_CONDITIONS['min_trend_score'] and
                stock_info['mdd'] >= SELECTION_CONDITIONS['max_mdd']):
            selection_results.append(stock_info)

    # 输出选股结果
    print(
        f"\n{Color.GREEN}✅ 选股完成 | 成功分析 {len(STOCK_POOL) - len(failed_stocks)} 只 | 失败 {len(failed_stocks)} 只{Color.RESET}")
    if failed_stocks:
        print(f"{Color.RED}❌ 失败标的：{', '.join(failed_stocks)}（数据不足/抓取失败）{Color.RESET}")

    # 排序：按上涨概率降序
    selection_results.sort(key=lambda x: x['prob'], reverse=True)

    # 打印选股结果
    print(f"\n{Color.PURPLE}=" * 80 + Color.RESET)
    print(f"{Color.PURPLE}📊 选股结果（共{len(selection_results)}只标的）{Color.RESET}")
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)
    if not selection_results:
        print(f"{Color.YELLOW}⚠️  暂无满足条件的标的，建议放宽选股条件或更换股票池{Color.RESET}")
        return

    # 表头
    print(
        f"{Color.CYAN}{'代码':<8}{'最新日期':<12}{'最新价':<10}{'上涨概率':<10}{'趋势得分':<10}{'RSI':<8}{'成交量倍率':<12}{'最大回撤':<10}{'预测准确率':<10}{Color.RESET}")
    print(f"{Color.CYAN}{'-' * 80}{Color.RESET}")

    # 逐行输出
    for stock in selection_results:
        # 颜色标注趋势得分
        trend_color = Color.GREEN if stock['trend_score'] == 1.0 else Color.YELLOW
        # 颜色标注最大回撤
        mdd_color = Color.GREEN if stock['mdd'] > -0.1 else Color.RED if stock['mdd'] < -0.2 else Color.YELLOW
        # 颜色标注上涨概率
        prob_color = Color.GREEN if stock['prob'] > 0.6 else Color.YELLOW if stock['prob'] > 0.55 else Color.RED

        print(f"{stock['code']:<8}{str(stock['latest_date']):<12}{stock['latest_price']:<10.2f}"
              f"{prob_color}{stock['prob']:<10.2%}{Color.RESET}"
              f"{trend_color}{stock['trend_score']:<10.1f}{Color.RESET}"
              f"{stock['rsi']:<8.1f}{stock['vol_ratio']:<12.2f}"
              f"{mdd_color}{stock['mdd']:<10.2%}{Color.RESET}"
              f"{stock['test_acc']:<10.2%}")

    # 选股建议
    print(f"\n{Color.CYAN}【选股建议】{Color.RESET}")
    top_stock = selection_results[0]
    print(f"├─ 首选标的：{top_stock['code']} | 上涨概率 {top_stock['prob']:.2%} | 趋势得分 {top_stock['trend_score']}")
    print(f"├─ 操作建议：{Color.GREEN}建议小仓位介入（≤30%），严格执行ATR止盈止损{Color.RESET}")
    print(f"└─ 风险提示：{Color.YELLOW}选股结果仅为参考，实盘需结合市场环境和个人风险承受能力{Color.RESET}")
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)

    # 保存选股结果到CSV
    save_path = f"auto_selection_result_{datetime.datetime.now().strftime('%Y%m%d')}.csv"
    pd.DataFrame(selection_results).to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"{Color.GREEN}✅ 选股结果已保存至：{save_path}{Color.RESET}")


# --- 启动函数 ---
if __name__ == "__main__":
    print(f"{Color.BLUE}=" * 80 + Color.RESET)
    print(f"{Color.BLUE}📈 股票量化策略 V13.0（终端增强+自动选股版）{Color.RESET}")
    print(f"{Color.BLUE}🔧 核心功能：趋势评分+成交量确认+ATR止盈止损+随机森林预测+自动选股{Color.RESET}")
    print(f"{Color.BLUE}💡 升级亮点：终端详细日志+交易注释+决策建议+颜色标注+自动选股{Color.RESET}")
    print(f"{Color.BLUE}=" * 80 + Color.RESET)

    # 选择功能
    print(f"\n{Color.YELLOW}请选择功能：{Color.RESET}")
    print(f"1. 单只股票回测（原功能）")
    print(f"2. 自动选股（新增功能）")
    choice = input(f"输入数字（1/2）：").strip()

    if choice == "1":
        # 单只股票回测（原流程）
        stock_code = input(f"\n{Color.YELLOW}请输入要测试的股票代码（如 601868/600519）：{Color.RESET}").strip()
        data = get_v13_data(stock_code)
        if data is not None:
            data = engineer_v13(data)
            run_v13_engine(data, stock_code)
            print(f"\n{Color.GREEN}🎉 所有流程执行完毕！建议结合净值曲线和回测报告分析策略优劣。{Color.RESET}")
        else:
            print(f"\n{Color.RED}❌ 策略运行失败，请检查股票代码（如600519）或网络连接。{Color.RESET}")
    elif choice == "2":
        # 自动选股
        auto_select_stocks()
    else:
        print(f"{Color.RED}❌ 无效选择，请输入1或2{Color.RESET}")