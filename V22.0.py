import pandas as pd
import numpy as np
import akshare as ak
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import datetime
import logging
import os
import itertools
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(OUTPUT_DIR, f"stock_strategy_{datetime.datetime.now().strftime('%Y%m%d')}.log"),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)


# 终端颜色配置
class Color:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    RESET = '\033[0m'


# 实盘交易规则
TRADING_RULES = {
    'slippage': 0.001,
    'commission_rate': 0.0003,
    'stamp_tax': 0.001,
    'min_commission': 5,
    'max_position_ratio': 0.8,
    'limit_up_down': 0.1
}

# 回测默认参数
DEFAULT_PARAMS = {
    'min_prob': 0.5,
    'stop_profit_atr': 1.5,
    'stop_loss_atr': 2.0,
    'stop_loss_rate': 0.02,
    'max_pos': 0.8,
    'initial_capital': 100000,
    'commission': 0.0012
}

# 自动选股配置
STOCK_POOL = [
    "600519", "601868", "000858", "002594", "601318",
    "000333", "600036", "002415", "300750", "600887"
]
SELECTION_CONDITIONS = {
    "min_prob": 0.5,
    "min_trend_score": 0.0,
    "max_mdd": -0.3
}
STOCK_INDUSTRY = {
    "600519": "白酒", "601868": "航运", "000858": "白酒", "002594": "锂电池",
    "601318": "保险", "000333": "家电", "600036": "银行", "002415": "半导体",
    "300750": "锂电池", "600887": "乳业"
}
INDUSTRY_MAP = {"白酒": 1, "航运": 2, "锂电池": 3, "保险": 4, "家电": 5, "银行": 6, "半导体": 7, "乳业": 8}


# --- 通用模型训练函数（新增） ---
def train_general_model(stock_pool):
    """训练全市场通用模型，再用个股微调"""
    print(f"{Color.BLUE}├─ 正在训练全市场通用模型（提升个股预测准确率）...{Color.RESET}")
    all_data = []
    # 收集股票池所有数据
    for code in stock_pool:
        print(f"{Color.BLUE}│  ├─ 收集 {code} 数据...{Color.RESET}")
        data = get_v13_data(code, is_general=True)
        if data is not None:
            data = engineer_v13(data, code)
            if data is not None and len(data) > 100:
                all_data.append(data)

    if not all_data:
        print(f"{Color.RED}│  └─ ❌ 通用模型训练失败：无有效数据{Color.RESET}")
        return None

    # 合并数据
    all_data = pd.concat(all_data, ignore_index=True)
    # 划分通用训练集（2023年6月-12月，最新规律）
    train_start = pd.to_datetime("2023-06-01")
    test_start = pd.to_datetime("2024-01-01")
    train_general = all_data[(all_data['日期'] >= train_start) & (all_data['日期'] < test_start)]

    if len(train_general) < 500:
        print(f"{Color.RED}│  └─ ❌ 通用模型训练数据不足（需≥500条）{Color.RESET}")
        return None

    # 核心特征集（增强版）
    features = ['RSI', 'Vol_Ratio', 'Trend_Score', 'MA5_BIAS', 'MA20_BIAS', '换手率', 'Vol_Change', 'ATR_Ratio',
                'Industry']
    # 训练通用模型
    general_model = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42
    )
    general_model.fit(train_general[features], train_general['Target'])
    print(f"{Color.GREEN}│  └─ ✅ 通用模型训练完成 | 训练数据量：{len(train_general)} 条{Color.RESET}")
    return general_model


def get_v13_data(symbol, is_general=False):
    """
    获取股票后复权日线数据（终极兼容版，适配所有akshare版本）
    :param symbol: 股票代码
    :param is_general: 是否为通用模型训练（简化输出）
    :return: 清洗后的日线DataFrame
    """
    if not is_general:
        print(f"\n{Color.BLUE}[1/5] 数据提取阶段 {Color.RESET}")
        print(f"{Color.BLUE}├─ 正在提取 {symbol} 2023年至今的后复权日线数据...{Color.RESET}")
    logging.info(f"开始提取 {symbol} 数据，起始日期20230101")
    try:
        # 1. 抓取数据（兼容所有版本，不指定fields）
        df = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date="20230101",
            adjust="hfq"
        )
        if df.empty:
            logging.error(f"{symbol} 数据为空，无行情数据")
            if not is_general:
                print(f"{Color.RED}└─ ❌ {symbol} 无可用行情数据（可能代码错误/停牌）{Color.RESET}")
            return None

        # 2. 动态提取关键列（放弃手动命名，按列的实际含义提取）
        # 先查看返回的列名，找到关键列的位置
        col_names = df.columns.tolist()
        key_cols = {}

        # 日期列（必选）：匹配包含"日期/时间"的列
        date_cols = [col for col in col_names if '日期' in col or '时间' in col]
        if date_cols:
            key_cols['日期'] = date_cols[0]
        else:
            key_cols['日期'] = col_names[0]  # 第一列默认是日期

        # 价格列（必选）
        price_mapping = {
            '开盘': ['开盘', '开盘价'],
            '最高': ['最高', '最高价'],
            '最低': ['最低', '最低价'],
            '收盘': ['收盘', '收盘价']
        }
        for target, keywords in price_mapping.items():
            match_cols = [col for col in col_names if any(kw in col for kw in keywords)]
            key_cols[target] = match_cols[0] if match_cols else None

        # 成交量列（必选）
        vol_cols = [col for col in col_names if '成交量' in col or '量' in col]
        key_cols['成交量'] = vol_cols[0] if vol_cols else None

        # 换手率列（可选）
        turnover_cols = [col for col in col_names if '换手率' in col]
        key_cols['换手率'] = turnover_cols[0] if turnover_cols else None

        # 3. 构建清洗后的DataFrame（只保留关键列）
        clean_df = pd.DataFrame()
        # 日期列（核心，强制处理）
        clean_df['日期'] = df[key_cols['日期']].astype(str)
        clean_df['日期'] = pd.to_datetime(clean_df['日期'], errors='coerce')
        clean_df = clean_df.dropna(subset=['日期'])  # 删除无效日期

        # 价格/成交量列（必选）
        for col in ['开盘', '最高', '最低', '收盘', '成交量']:
            if key_cols[col] is not None:
                clean_df[col] = df[key_cols[col]].fillna(0)
            else:
                logging.warning(f"{symbol} 缺少{col}列，填充0")
                clean_df[col] = 0

        # 换手率列（可选，容错）
        if key_cols['换手率'] is not None:
            clean_df['换手率'] = df[key_cols['换手率']].fillna(0)
        else:
            clean_df['换手率'] = 0

        # 4. 数据类型校验（确保数值列是浮点数）
        for col in ['开盘', '最高', '最低', '收盘', '成交量', '换手率']:
            clean_df[col] = pd.to_numeric(clean_df[col], errors='coerce').fillna(0)

        if not is_general:
            print(
                f"{Color.GREEN}└─ ✅ 数据提取成功 | 总数据量：{len(clean_df)} 条 | 时间范围：{clean_df['日期'].min().date()} 至 {clean_df['日期'].max().date()}{Color.RESET}")
        logging.info(f"{symbol} 数据提取成功，共{len(clean_df)}条日线数据")
        return clean_df

    except Exception as e:
        logging.error(f"{symbol} 数据抓取失败: {str(e)}")
        if not is_general:
            print(f"{Color.RED}└─ ❌ 抓取失败：{e}（建议检查股票代码是否为6位纯数字，如600519）{Color.RESET}")
        return None
def engineer_v13(df, code):
    """
    特征工程：增强版（新增乖离率/换手率/成交量变化率/ATR占比/行业因子）
    :param df: 原始数据
    :param code: 股票代码（用于行业因子）
    :return: 特征工程后的数据
    """
    print(f"\n{Color.BLUE}[2/5] 特征工程阶段 {Color.RESET}")
    print(f"{Color.BLUE}├─ 正在计算增强版核心技术指标...{Color.RESET}")
    df = df.copy()

    # 1. 基础收益率
    df['Ret'] = df['收盘'].pct_change()

    # 2. 均线系统
    df['MA5'] = df['收盘'].rolling(5).mean()  # 5日均线
    df['MA20'] = df['收盘'].rolling(20).mean()  # 20日均线
    df['MA60'] = df['收盘'].rolling(60).mean()  # 60日均线

    # 3. 成交量倍率（主力资金判断）
    df['Vol_MA5'] = df['成交量'].rolling(5).mean()
    df['Vol_Ratio'] = df['成交量'] / df['Vol_MA5'].shift(1)
    df['Vol_Ratio'] = df['Vol_Ratio'].replace([np.inf, -np.inf], np.nan)
    df['Vol_Ratio'] = df['Vol_Ratio'].clip(0, 10)

    # 4. 趋势得分（核心交易信号）
    df['Trend_Score'] = 0.0
    df.loc[df['收盘'] > df['MA60'], 'Trend_Score'] = 1.0  # 强趋势
    df.loc[(df['MA5'] > df['MA20']) & (df['Vol_Ratio'] > 1.5) & (df['收盘'] <= df['MA60']), 'Trend_Score'] = 0.3  # 弱趋势

    # 5. ATR（平均真实波幅）+ ATR占比
    high_low = df['最高'] - df['最低']
    high_close = (df['最高'] - df['收盘'].shift()).abs()
    low_close = (df['最低'] - df['收盘'].shift()).abs()
    df['ATR'] = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1).rolling(14).mean()
    df['ATR'] = df['ATR'].bfill()
    df['ATR_Ratio'] = df['ATR'] / df['收盘'] * 100  # ATR占股价比例

    # 6. RSI（相对强弱指数）
    delta = df['收盘'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    loss = loss.replace(0, 1e-6)
    df['RSI'] = 100 - (100 / (1 + gain / loss))
    df['RSI'] = df['RSI'].clip(0, 100)

    # 7. 新增特征：均线乖离率（超买超卖判断）
    df['MA5_BIAS'] = (df['收盘'] - df['MA5']) / df['MA5'] * 100
    df['MA20_BIAS'] = (df['收盘'] - df['MA20']) / df['MA20'] * 100

    # 8. 新增特征：成交量变化率
    df['Vol_Change'] = df['成交量'].pct_change()
    df['Vol_Change'] = df['Vol_Change'].fillna(0)

    # 9. 新增特征：行业因子
    industry = STOCK_INDUSTRY.get(code, 0)
    df['Industry'] = INDUSTRY_MAP.get(industry, 0)

    # 10. 预测目标（明日是否上涨）
    df['Target'] = (df['Ret'].shift(-1) > 0).astype(int)

    # 清洗无效数据
    df_clean = df.dropna()
    # 输出特征工程统计
    trend_1_count = len(df_clean[df_clean['Trend_Score'] == 1.0])
    trend_03_count = len(df_clean[df_clean['Trend_Score'] == 0.3])
    print(f"{Color.GREEN}├─ ✅ 特征计算完成 | 有效数据量：{len(df_clean)} 条（剔除NaN后）{Color.RESET}")
    print(f"{Color.GREEN}├─ 📊 趋势信号统计：{Color.RESET}")
    print(f"{Color.GREEN}│  ├─ 强趋势信号（Trend_Score=1.0）：{trend_1_count} 次{Color.RESET}")
    print(f"{Color.GREEN}│  └─ 弱趋势信号（Trend_Score=0.3）：{trend_03_count} 次{Color.RESET}")
    logging.info(f"特征工程完成，有效数据行数：{len(df_clean)} | 强趋势{trend_1_count}次 | 弱趋势{trend_03_count}次")
    return df_clean


def run_v13_engine(df, symbol, is_selection=False, general_model=None):
    """
    模型训练 + 回测引擎（增强版）
    :param df: 特征工程后的数据
    :param symbol: 股票代码
    :param is_selection: 是否为选股模式
    :param general_model: 通用模型（用于微调）
    :return: 回测结果/选股指标
    """
    # 核心特征集（增强版）
    features = ['RSI', 'Vol_Ratio', 'Trend_Score', 'MA5_BIAS', 'MA20_BIAS', '换手率', 'Vol_Change', 'ATR_Ratio',
                'Industry']
    # 划分训练集（2023年6月-12月）和测试集（2024年至今）
    train_start = pd.to_datetime("2023-06-01")
    test_start = pd.to_datetime("2024-01-01")
    train = df[(df['日期'] >= train_start) & (df['日期'] < test_start)]
    test = df[df['日期'] >= test_start].copy()

    # 数据量校验
    if len(train) < 100 or len(test) < 50:
        logging.error(f"{symbol} 训练/测试数据量不足（训练{len(train)}条，测试{len(test)}条）")
        if not is_selection:
            print(f"\n{Color.RED}[3/5] 模型训练阶段 {Color.RESET}")
            print(
                f"{Color.RED}└─ ❌ 数据量不足 | 训练集需≥100条（当前{len(train)}）| 测试集需≥50条（当前{len(test)}）{Color.RESET}")
        return None

    # 模型参数优化（增强版网格搜索）
    if not is_selection:
        print(f"\n{Color.BLUE}[3/5] 模型训练阶段 {Color.RESET}")
        print(f"{Color.BLUE}├─ 训练集：2023年6月-12月（{len(train)} 条）| 测试集：2024年至今（{len(test)} 条）{Color.RESET}")
        print(f"{Color.BLUE}├─ 正在网格搜索最优随机森林参数...{Color.RESET}")

    # 增强版参数网格
    param_grid = {
        'n_estimators': [300, 500, 800],
        'max_depth': [5, 8, 12],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }

    # 模型训练（通用模型+个股微调）
    if general_model is not None:
        # 用通用模型微调
        model = general_model
        model.fit(train[features], train['Target'])
        best_params = "通用模型微调"
    else:
        # 网格搜索最优模型
        grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, n_jobs=-1)
        grid.fit(train[features], train['Target'])
        best_params = grid.best_params_
        model = RandomForestClassifier(**best_params, random_state=42)
        model.fit(train[features], train['Target'])

    if not is_selection:
        print(f"{Color.GREEN}├─ ✅ 最优参数确定：{best_params}（兼顾准确率和泛化能力）{Color.RESET}")

    # 预测上涨概率
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    # 选股模式：仅返回关键指标
    if is_selection:
        latest_data = test.iloc[-1]
        # 计算最大回撤
        test['Equity'] = (1 + test['Ret']).cumprod()
        equity_cummax = test['Equity'].cummax()
        mdd = ((test['Equity'] - equity_cummax) / equity_cummax).min()
        # 测试集准确率
        test['Pred'] = model.predict(test[features])
        test_acc = (test['Pred'] == test['Target']).mean()
        return {
            "code": symbol,
            "latest_date": latest_data['日期'].date(),
            "latest_price": latest_data['收盘'],
            "prob": latest_data['Prob'],
            "trend_score": latest_data['Trend_Score'],
            "rsi": latest_data['RSI'],
            "vol_ratio": latest_data['Vol_Ratio'],
            "mdd": mdd,
            "test_acc": test_acc
        }

    # 模型准确率统计
    train_acc = model.score(train[features], train['Target'])
    test['Pred'] = model.predict(test[features])
    test_acc = (test['Pred'] == test['Target']).mean()
    print(f"{Color.GREEN}├─ 📊 模型准确率：训练集 {train_acc:.2%} | 测试集 {test_acc:.2%}{Color.RESET}")
    print(f"{Color.YELLOW}└─ ⚠️  注：测试集准确率≠实盘收益率，仅代表涨跌预测正确率{Color.RESET}")

    # --- 核心交易仿真：止盈+止损+风险控制 ---
    print(f"\n{Color.BLUE}[4/5] 策略回测阶段 {Color.RESET}")
    print(f"{Color.BLUE}├─ 风险控制参数：最大仓位80% | 单笔最大亏损2% | ATR止盈1.5倍 | ATR止损2倍{Color.RESET}")
    print(f"{Color.BLUE}├─ 正在逐笔模拟交易（共{len(test)} 个交易日）...{Color.RESET}")

    # 初始化回测变量
    positions = []
    current_pos = 0.0
    highest_price_since_entry = 0.0
    entry_price = 0.0
    trade_records = []
    fee_total = 0.0
    max_win_trade = 0.0
    max_loss_trade = 0.0

    # 逐行回测
    for i in range(len(test)):
        row = test.iloc[i]
        date = row['日期'].date()
        price = row['收盘']
        atr = row['ATR']
        prob = row['Prob']
        trend_score = row['Trend_Score']
        target_pos = 0.0

        # 仓位判断
        if prob > SELECTION_CONDITIONS['min_prob']:
            if trend_score == 1.0:
                target_pos = 0.8
            elif trend_score == 0.3:
                target_pos = 0.3
        elif prob > 0.5:
            target_pos = current_pos

        # 止盈止损逻辑
        trigger_reason = ""
        if current_pos > 0:
            highest_price_since_entry = max(highest_price_since_entry, price)
            # 止盈
            if price < (highest_price_since_entry - 1.5 * atr):
                target_pos = 0.0
                trigger_reason = f"止盈（从高点{highest_price_since_entry:.2f}跌1.5倍ATR={1.5 * atr:.2f}）"
            # 止损
            loss_rate = (price - entry_price) / entry_price
            if loss_rate < -0.02 or price < (entry_price - 2 * atr):
                target_pos = 0.0
                trigger_reason = f"止损（亏损率{loss_rate:.2%} / 跌2倍ATR={2 * atr:.2f}）"
        else:
            highest_price_since_entry = price
            entry_price = price

        # 仓位调整 & 交易记录
        if target_pos != current_pos:
            fee = abs(target_pos - current_pos) * price * 100000 * 0.0012
            fee_total += fee
            if target_pos > current_pos:
                trade_type = "开仓"
                entry_price = price
                print(
                    f"{Color.CYAN}│  [{date}] {trade_type} | 价格：{price:.2f} | 仓位：{current_pos:.0%}→{target_pos:.0%} | 上涨概率：{prob:.2%} | 趋势得分：{trend_score}{Color.RESET}")
            else:
                trade_type = "平仓"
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
                    'reason': trigger_reason if trigger_reason else "信号消失（概率<50%）"
                })
                print(
                    f"{Color.CYAN}│  [{date}] {trade_type} | 价格：{price:.2f} | 仓位：{current_pos:.0%}→{target_pos:.0%} | 原因：{trigger_reason if trigger_reason else '信号消失（概率<50%）'}{Color.RESET}")

        # 仓位限制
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
    """可视化回测结果（增强版）"""
    print(f"\n{Color.BLUE}[5/5] 结果输出阶段 {Color.RESET}")
    print(f"{Color.BLUE}├─ 正在生成净值曲线和仓位图...{Color.RESET}")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(20, 12), gridspec_kw={'height_ratios': [3, 1]})

    # 1. 净值曲线图（标注最大回撤）
    ax1.plot(df['日期'], df['Equity'], color='#E31A1C', lw=3, label='V13.0 增强版策略')
    ax1.plot(df['日期'], df['Base_Equity'], color='gray', ls='--', alpha=0.5, label='基准（买入持有）')
    ax1.set_title(f"{symbol} 增强版策略回测结果（2024年至今）", fontsize=20, pad=20)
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
    save_path = f"{symbol}_enhanced_strategy_result_{datetime.datetime.now().strftime('%Y%m%d')}.png"
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"{Color.GREEN}├─ ✅ 图表已保存至：{save_path}{Color.RESET}")

    # 核心归因报告（增强版）
    final_equity = df['Equity'].iloc[-1]
    base_equity = df['Base_Equity'].iloc[-1]
    strategy_return = (final_equity / 100000) - 1
    base_return = (base_equity / 100000) - 1
    # 夏普比率
    strategy_ret_mean = df['Strategy_Ret'].mean()
    strategy_ret_std = df['Strategy_Ret'].std()
    sharpe = (strategy_ret_mean / strategy_ret_std) * np.sqrt(252) if strategy_ret_std != 0 else 0
    # 最大回撤
    equity_cummax = df['Equity'].cummax()
    mdd = ((df['Equity'] - equity_cummax) / equity_cummax).min()
    # 日胜率
    win_days = len(df[df['Strategy_Ret'] > 0])
    total_days = len(df)
    win_rate_day = win_days / total_days if total_days > 0 else 0

    # 打印详细报告
    print(f"\n{Color.PURPLE}=" * 80 + Color.RESET)
    print(f"{Color.PURPLE}📊 {symbol} 增强版策略回测详细报告（2024年至今）{Color.RESET}")
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)
    print(f"{Color.CYAN}【基础信息】{Color.RESET}")
    print(f"├─ 初始本金：100,000.00 元")
    print(f"├─ 测试周期：{df['日期'].min().date()} 至 {df['日期'].max().date()}（共{len(df)} 个交易日）")
    print(f"└─ 交易成本：0.12%/次（印花税+佣金）")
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

    # 日志记录
    logging.info(
        f"{symbol} 增强版回测完成 | 最终净值：{final_equity:.2f} | 夏普：{sharpe:.4f} | 最大回撤：{mdd:.2%} | 收益率：{strategy_return:.2%}")
    print(f"\n{Color.GREEN}✅ 增强版策略回测全部完成！日志文件已保存，图表已导出。{Color.RESET}")


# --- 自动选股核心函数（增强版） ---
# --- 自动选股核心函数（增强版）---
def auto_select_stocks():
    """自动选股（增强版：通用模型+行业因子+放宽条件）"""
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)
    print(f"{Color.PURPLE}📈 自定义股票池选股模块（增强版V13.0）{Color.RESET}")
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)

    # ============== 这里改成手动输入股票代码 ==============
    input_str = input(f"{Color.YELLOW}请输入你要分析的股票代码，用逗号/空格分隔：{Color.RESET}").strip()
    # 支持逗号、空格、中文逗号分隔
    import re
    STOCK_POOL = re.split(r'[,，\s]+', input_str)
    STOCK_POOL = [code.strip() for code in STOCK_POOL if code.strip()]
    # ======================================================

    print(f"{Color.BLUE}【选股配置】{Color.RESET}")
    print(f"├─ 股票池：{', '.join(STOCK_POOL)}（共{len(STOCK_POOL)}只标的）")
    print(
        f"├─ 选股条件：上涨概率≥{SELECTION_CONDITIONS['min_prob']:.0%} | 趋势得分>0 | 最大回撤≥{SELECTION_CONDITIONS['max_mdd']:.0%}")
    print(f"└─ 增强优化：通用模型+行业因子+8维特征+最新训练数据{Color.RESET}")
    print(f"\n{Color.BLUE}【选股进度】{Color.RESET}")

    # 第一步：训练通用模型
    general_model = train_general_model(STOCK_POOL)

    # 第二步：遍历股票池选股
    selection_results = []
    failed_stocks = []

    for idx, code in enumerate(STOCK_POOL, 1):
        print(f"{Color.BLUE}├─ [{idx}/{len(STOCK_POOL)}] 正在分析 {code}...{Color.RESET}")
        # 获取数据
        data = get_v13_data(code, is_general=True)
        if data is None:
            failed_stocks.append(code)
            continue
        # 特征工程
        data = engineer_v13(data, code)
        if data is None or len(data) < 150:
            failed_stocks.append(code)
            continue
        # 计算选股指标（通用模型微调）
        stock_info = run_v13_engine(data, code, is_selection=True, general_model=general_model)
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
        print(f"{Color.YELLOW}⚠️  暂无满足条件的标的，建议进一步放宽选股条件（如min_prob=0.45）{Color.RESET}")
        return

    # 表头
    print(
        f"{Color.CYAN}{'代码':<8}{'最新日期':<12}{'最新价':<10}{'上涨概率':<10}{'趋势得分':<10}{'RSI':<8}{'成交量倍率':<12}{'最大回撤':<10}{'预测准确率':<10}{Color.RESET}")
    print(f"{Color.CYAN}{'-' * 80}{Color.RESET}")

    # 逐行输出（颜色标注）
    for stock in selection_results:
        # 上涨概率颜色
        prob_color = Color.GREEN if stock['prob'] > 0.6 else Color.YELLOW if stock['prob'] > 0.5 else Color.RED
        # 趋势得分颜色
        trend_color = Color.GREEN if stock['trend_score'] == 1.0 else Color.YELLOW
        # 最大回撤颜色
        mdd_color = Color.GREEN if stock['mdd'] > -0.1 else Color.YELLOW if stock['mdd'] > -0.2 else Color.RED
        # 准确率颜色
        acc_color = Color.GREEN if stock['test_acc'] > 0.55 else Color.YELLOW if stock['test_acc'] > 0.5 else Color.RED

        print(f"{stock['code']:<8}{str(stock['latest_date']):<12}{stock['latest_price']:<10.2f}"
              f"{prob_color}{stock['prob']:<10.2%}{Color.RESET}"
              f"{trend_color}{stock['trend_score']:<10.1f}{Color.RESET}"
              f"{stock['rsi']:<8.1f}{stock['vol_ratio']:<12.2f}"
              f"{mdd_color}{stock['mdd']:<10.2%}{Color.RESET}"
              f"{acc_color}{stock['test_acc']:<10.2%}{Color.RESET}")

    # 选股建议
    print(f"\n{Color.CYAN}【选股建议】{Color.RESET}")
    if selection_results:
        top_stock = selection_results[0]
        print(f"├─ 首选标的：{top_stock['code']} | 上涨概率 {top_stock['prob']:.2%} | 趋势得分 {top_stock['trend_score']}")
        print(
            f"├─ 准确率评估：{acc_color}{top_stock['test_acc']:.2%}{Color.RESET} | {'有参考价值' if top_stock['test_acc'] > 0.55 else '参考价值有限' if top_stock['test_acc'] > 0.5 else '建议反着操作'}")
        print(f"├─ 操作建议：{Color.GREEN}小仓位介入（≤10%仓位），严格执行ATR止盈止损{Color.RESET}")
    print(f"└─ 风险提示：{Color.YELLOW}选股结果仅为参考，实盘需结合市场环境和个人风险承受能力{Color.RESET}")
    print(f"{Color.PURPLE}=" * 80 + Color.RESET)

    save_path = os.path.join(OUTPUT_DIR, f"auto_selection_enhanced_result_{datetime.datetime.now().strftime('%Y%m%d')}.csv")
    pd.DataFrame(selection_results).to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"{Color.GREEN}✅ 增强版选股结果已保存至：{save_path}{Color.RESET}")

    # 生成新手实操建议
    generate_trade_advice(selection_results)


def generate_trade_advice(selection_results):
    """
    为选股结果生成新手友好的实操建议：挂单上下限、卖出条件、操作步骤
    :param selection_results: 自动选股的结果列表（包含个股数据）
    :return: 带实操建议的选股结果
    """
    # 强制打印新手提示（优先显示）
    print("\n" + "=" * 80)
    print(Color.PURPLE + "📝 新手实操交易建议（下1-3个交易日）" + Color.RESET)
    print("=" * 80)
    print(Color.YELLOW + "💡 新手提示：以下价格均为参考，实盘需结合当日集合竞价调整！" + Color.RESET)
    print("-" * 80)

    # 遍历每只选股标的生成建议（兼容不同格式的选股结果）
    for idx, stock in enumerate(selection_results):
        # 适配不同格式的选股结果（字典/Series）
        if isinstance(stock, pd.Series):
            stock = stock.to_dict()

        # 提取核心数据（容错：避免字段缺失报错）
        code = stock.get('代码', f'未知标的{idx + 1}')
        latest_price = stock.get('最新价', 0)
        prob = stock.get('上涨概率', 0)
        # 处理概率格式（兼容百分比字符串/小数）
        if isinstance(prob, str) and '%' in prob:
            prob = float(prob.replace('%', '')) / 100
        trend_score = stock.get('趋势得分', 0)

        # 跳过价格为0的无效标的
        if latest_price == 0:
            continue

        # 1. 计算核心价格区间（新手友好版）
        buy_upper = round(latest_price * 1.01, 2)  # 买入上限：+1%
        buy_lower = round(latest_price * 0.985, 2)  # 买入下限：-1.5%
        stop_profit_conservative = round(latest_price * 1.02, 2)  # 保守止盈：+2%
        stop_profit_aggressive = round(latest_price * 1.03, 2)  # 激进止盈：+3%
        stop_loss = round(latest_price * 0.98, 2)  # 止损：-2%

        # 2. 仓位建议（新手低仓位原则）
        if prob > 0.6 and trend_score == 1.0:
            position = "建议总仓位：10%（新手最多拿10%本金买这只，比如10万本金买1万）"
        elif prob > 0.5 and trend_score == 1.0:
            position = "建议总仓位：5%（轻仓试错，别重仓）"
        else:
            position = "建议总仓位：0%（信号弱，观望即可）"

        # 3. 打印实操建议（确保新手提示显示）
        print("\n" + Color.BLUE + f"【标的：{code}】" + Color.RESET)

        print(Color.CYAN + "1. 买入挂单（下1个交易日）：" + Color.RESET)
        print(f"   ├─ 挂单上限：{Color.GREEN}{buy_upper} 元{Color.RESET}（别高于这个价买，避免追高）")
        print(f"   ├─ 挂单下限：{Color.YELLOW}{buy_lower} 元{Color.RESET}（跌到这个价附近再买，逢低吸）")
        print(
            f"   └─ 最优挂单：{Color.CYAN}{round((buy_upper + buy_lower) / 2, 2)} 元{Color.RESET}（中间价，不用纠结几分钱）")

        print(Color.CYAN + "2. 卖出条件（持有期间）：" + Color.RESET)
        print(f"   ├─ 1. {Color.GREEN}保守止盈：股价涨到 {stop_profit_conservative} 元，卖出50%仓位；{Color.RESET}")
        print(f"   ├─ 2. {Color.GREEN}激进止盈：股价涨到 {stop_profit_aggressive} 元，卖出剩余50%仓位；{Color.RESET}")
        print(f"   ├─ 3. {Color.RED}止损离场：股价跌到 {stop_loss} 元，无条件全部卖出（新手别扛亏）；{Color.RESET}")
        print(f"   ├─ 4. 时间止损：持有3个交易日仍未涨到止盈价，无论盈亏都卖出；")
        print(f"   └─ 5. 信号消失：次日上涨概率<50%，立即卖出。")

        print(Color.CYAN + "3. 仓位控制（新手必看）：" + Color.RESET)
        print(f"   └─ {Color.PURPLE}{position}{Color.RESET}")

        print(Color.CYAN + "4. 新手操作步骤：" + Color.RESET)
        print(f"   ├─ 步骤1：次日9:25集合竞价结束后，看当前价格是否在 {buy_lower}-{buy_upper} 之间；")
        print(f"   ├─ 步骤2：在区间内就挂单买入（按最优挂单价），超出区间就放弃；")
        print(f"   ├─ 步骤3：买入后设置止盈止损提醒（手机APP/交易软件都有这功能）；")
        print(f"   └─ 步骤4：触发任何一个卖出条件，立即执行，别犹豫！")

    # 保存建议到CSV
    save_path = os.path.join(OUTPUT_DIR, f"trade_advice_{datetime.datetime.now().strftime('%Y%m%d')}.csv")
    pd.DataFrame(selection_results).to_csv(save_path, index=False, encoding='utf-8-sig')
    print("\n" + Color.GREEN + f"✅ 实操建议已保存到：{save_path}" + Color.RESET)
    print(Color.RED + "⚠️  风险提示：以上建议仅为技术分析参考，不构成投资建议！新手先小仓位试错，别梭哈！" + Color.RESET)
    print("=" * 80)
    return selection_results


# ==================== 新功能：批量回测 ====================
def batch_backtest():
    """菜单3：多股票批量回测，汇总到 CSV"""
    print(f"\n{Color.PURPLE}===== 批量回测 ====={Color.RESET}")
    codes_input = input(f"{Color.YELLOW}输入股票代码（多个用逗号分隔）：{Color.RESET}").strip()
    codes = [c.strip() for c in codes_input.replace('，', ',').split(',') if c.strip()]
    if not codes:
        print(f"{Color.RED}❌ 无有效股票代码{Color.RESET}")
        return

    results = []
    for code in codes:
        print(f"\n{Color.BLUE}--- {code} ---{Color.RESET}")
        df = get_v13_data(code, is_general=True)
        if df is None or len(df) < 150:
            print(f"{Color.RED}{code} 数据不足，跳过{Color.RESET}")
            continue
        df = engineer_v13(df, code)
        df = run_v13_engine(df, code, is_selection=False, general_model=None)
        if df is None:
            continue
        final = df['Equity'].iloc[-1]
        base = df['Base_Equity'].iloc[-1]
        ret = final / 100000 - 1
        base_ret = base / 100000 - 1
        sharpe = (df['Strategy_Ret'].mean() / (df['Strategy_Ret'].std() + 1e-8)) * np.sqrt(252)
        mdd = ((df['Equity'] - df['Equity'].cummax()) / df['Equity'].cummax()).min()
        win_rate = (df['Strategy_Ret'] > 0).mean()
        results.append({
            '代码': code, '最终净值': round(final, 2),
            '收益率': f"{ret:.2%}", '基准收益': f"{base_ret:.2%}",
            '夏普比率': round(sharpe, 4),
            '最大回撤': f"{mdd:.2%}", '日胜率': f"{win_rate:.2%}"
        })

    if results:
        summary = pd.DataFrame(results)
        print(f"\n{Color.GREEN}===== 批量回测汇总 ====={Color.RESET}")
        print(summary.to_string(index=False))
        path = os.path.join(OUTPUT_DIR, f"batch_backtest_{datetime.datetime.now().strftime('%Y%m%d')}.csv")
        summary.to_csv(path, index=False, encoding='utf-8-sig')
        print(f"{Color.GREEN}✅ 已保存至 {path}{Color.RESET}")
    else:
        print(f"{Color.RED}❌ 无成功回测的标的{Color.RESET}")


# ==================== 新功能：参数寻优 ====================
def parameter_optimization():
    """菜单4：单只股票遍历 prob 阈值 × 止盈止损参数，输出对比表"""
    print(f"\n{Color.PURPLE}===== 参数寻优 ====={Color.RESET}")
    code = input(f"{Color.YELLOW}输入股票代码：{Color.RESET}").strip()
    if not code:
        return

    df = get_v13_data(code, is_general=True)
    if df is None or len(df) < 150:
        print(f"{Color.RED}❌ 数据不足{Color.RESET}")
        return
    df = engineer_v13(df, code)

    # 训练一次模型，复用
    features = ['RSI', 'Vol_Ratio', 'Trend_Score', 'MA5_BIAS', 'MA20_BIAS',
                '换手率', 'Vol_Change', 'ATR_Ratio', 'Industry']
    train_start = pd.to_datetime("2023-06-01")
    test_start = pd.to_datetime("2024-01-01")
    train = df[(df['日期'] >= train_start) & (df['日期'] < test_start)]
    test = df[df['日期'] >= test_start].copy()
    if len(train) < 100 or len(test) < 50:
        print(f"{Color.RED}❌ 训练/测试数据不足{Color.RESET}")
        return

    model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
    model.fit(train[features], train['Target'])
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    # 参数网格
    prob_grid = [0.45, 0.50, 0.55, 0.60]
    sp_atr_grid = [1.0, 1.5, 2.0]
    sl_atr_grid = [1.5, 2.0, 2.5]

    print(f"{Color.BLUE}正在遍历 {len(prob_grid)*len(sp_atr_grid)*len(sl_atr_grid)} 组参数...{Color.RESET}")
    results = []
    for min_prob, sp_atr, sl_atr in itertools.product(prob_grid, sp_atr_grid, sl_atr_grid):
        metrics = _backtest_with_params(test, min_prob, sp_atr, sl_atr)
        if metrics:
            results.append({
                'min_prob': min_prob, '止盈ATR': sp_atr, '止损ATR': sl_atr,
                **metrics
            })

    if not results:
        print(f"{Color.RED}❌ 所有参数组合均失败{Color.RESET}")
        return

    summary = pd.DataFrame(results).sort_values('夏普比率', ascending=False)
    print(f"\n{Color.GREEN}===== 参数寻优结果（按夏普降序） ====={Color.RESET}")
    print(summary.head(10).to_string(index=False))
    path = os.path.join(OUTPUT_DIR, f"param_opt_{code}_{datetime.datetime.now().strftime('%Y%m%d')}.csv")
    summary.to_csv(path, index=False, encoding='utf-8-sig')
    print(f"{Color.GREEN}✅ 已保存至 {path}{Color.RESET}")


def _backtest_with_params(test, min_prob, sp_atr, sl_atr):
    """简化版回测，仅返回关键指标（供参数寻优/策略对比复用）"""
    positions = []
    current_pos = 0.0
    entry_price = 0.0
    highest = 0.0

    for i in range(len(test)):
        row = test.iloc[i]
        price = row['收盘']
        atr = row['ATR']
        prob = row['Prob']
        trend = row['Trend_Score']
        target = 0.0

        if prob > min_prob:
            if trend == 1.0:
                target = 0.8
            elif trend == 0.3:
                target = 0.3
        elif prob > 0.5:
            target = current_pos

        if current_pos > 0:
            highest = max(highest, price)
            if price < highest - sp_atr * atr:
                target = 0.0
            loss_rate = (price - entry_price) / entry_price if entry_price > 0 else 0
            if loss_rate < -0.02 or price < entry_price - sl_atr * atr:
                target = 0.0
        else:
            highest = price
            entry_price = price

        if target > current_pos:
            entry_price = price
        current_pos = min(target, 0.8)
        positions.append(current_pos)

    if not positions:
        return None
    test = test.copy()
    test['Pos'] = positions
    test['Strategy_Ret'] = test['Pos'] * test['Ret'] - test['Pos'].diff().abs().fillna(0) * 0.0012
    test['Equity'] = (1 + test['Strategy_Ret']).cumprod() * 100000
    final = test['Equity'].iloc[-1]
    ret = final / 100000 - 1
    sharpe = (test['Strategy_Ret'].mean() / (test['Strategy_Ret'].std() + 1e-8)) * np.sqrt(252)
    mdd = ((test['Equity'] - test['Equity'].cummax()) / test['Equity'].cummax()).min()
    win_rate = (test['Strategy_Ret'] > 0).mean()
    return {
        '收益率': f"{ret:.2%}", '夏普比率': round(sharpe, 4),
        '最大回撤': f"{mdd:.2%}", '日胜率': f"{win_rate:.2%}"
    }


# ==================== 新功能：策略对比 ====================
def strategy_comparison():
    """菜单5：单只股票 + 多组参数并排对比"""
    print(f"\n{Color.PURPLE}===== 策略对比 ====={Color.RESET}")
    code = input(f"{Color.YELLOW}输入股票代码：{Color.RESET}").strip()
    if not code:
        return

    print(f"{Color.CYAN}输入多组参数，每组格式：min_prob,止盈ATR,止损ATR{Color.RESET}")
    print(f"{Color.CYAN}例如：0.5,1.5,2.0  多组用分号分隔{Color.RESET}")
    user_input = input(f"{Color.YELLOW}参数组：{Color.RESET}").strip()
    param_sets = []
    for chunk in user_input.split(';'):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            p, sp, sl = chunk.split(',')
            param_sets.append((float(p), float(sp), float(sl)))
        except ValueError:
            print(f"{Color.RED}忽略无效组：{chunk}{Color.RESET}")

    if not param_sets:
        print(f"{Color.RED}❌ 无有效参数组{Color.RESET}")
        return

    df = get_v13_data(code, is_general=True)
    if df is None or len(df) < 150:
        print(f"{Color.RED}❌ 数据不足{Color.RESET}")
        return
    df = engineer_v13(df, code)

    features = ['RSI', 'Vol_Ratio', 'Trend_Score', 'MA5_BIAS', 'MA20_BIAS',
                '换手率', 'Vol_Change', 'ATR_Ratio', 'Industry']
    train_start = pd.to_datetime("2023-06-01")
    test_start = pd.to_datetime("2024-01-01")
    train = df[(df['日期'] >= train_start) & (df['日期'] < test_start)]
    test = df[df['日期'] >= test_start].copy()
    if len(train) < 100 or len(test) < 50:
        print(f"{Color.RED}❌ 训练/测试数据不足{Color.RESET}")
        return

    model = RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42)
    model.fit(train[features], train['Target'])
    test['Prob'] = model.predict_proba(test[features])[:, 1]

    rows = []
    for i, (p, sp, sl) in enumerate(param_sets, 1):
        m = _backtest_with_params(test, p, sp, sl)
        if m:
            rows.append({
                '组别': f"组{i}", 'min_prob': p, '止盈ATR': sp, '止损ATR': sl,
                **m
            })
        else:
            rows.append({'组别': f"组{i}", 'min_prob': p, '止盈ATR': sp, '止损ATR': sl,
                         '收益率': 'N/A', '夏普比率': 'N/A', '最大回撤': 'N/A', '日胜率': 'N/A'})

    summary = pd.DataFrame(rows)
    print(f"\n{Color.GREEN}===== 策略对比结果 ====={Color.RESET}")
    print(summary.to_string(index=False))
    path = os.path.join(OUTPUT_DIR, f"strategy_compare_{code}_{datetime.datetime.now().strftime('%Y%m%d')}.csv")
    summary.to_csv(path, index=False, encoding='utf-8-sig')
    print(f"{Color.GREEN}✅ 已保存至 {path}{Color.RESET}")


# ==================== 新功能：Excel 导出 ====================
def export_excel():
    """菜单6：把最近一次回测/选股结果汇总到多 sheet Excel"""
    try:
        from openpyxl import Workbook
    except ImportError:
        print(f"{Color.RED}❌ 缺少 openpyxl，请先 pip install openpyxl{Color.RESET}")
        return

    print(f"\n{Color.PURPLE}===== Excel 导出 ====={Color.RESET}")
    code = input(f"{Color.YELLOW}输入要导出的股票代码：{Color.RESET}").strip()
    if not code:
        return

    df = get_v13_data(code, is_general=True)
    if df is None:
        print(f"{Color.RED}❌ 数据抓取失败{Color.RESET}")
        return
    df = engineer_v13(df, code)
    bt = run_v13_engine(df, code, is_selection=False, general_model=None)
    if bt is None:
        print(f"{Color.RED}❌ 回测失败{Color.RESET}")
        return

    trade_records = []
    pos_diff = bt['Pos'].diff().fillna(bt['Pos'].iloc[0])
    entry_price = 0.0
    for i in range(len(bt)):
        delta = pos_diff.iloc[i]
        if delta > 0.001:
            entry_price = bt['收盘'].iloc[i]
            trade_records.append({
                '日期': bt['日期'].iloc[i].date(),
                '类型': '开仓',
                '价格': round(bt['收盘'].iloc[i], 2),
                '仓位': f"{bt['Pos'].iloc[i]:.0%}",
                '上涨概率': f"{bt['Prob'].iloc[i]:.2%}"
            })
        elif delta < -0.001:
            exit_price = bt['收盘'].iloc[i]
            ret = (exit_price - entry_price) / entry_price if entry_price > 0 else 0
            trade_records.append({
                '日期': bt['日期'].iloc[i].date(),
                '类型': '平仓',
                '价格': round(exit_price, 2),
                '仓位': f"{bt['Pos'].iloc[i]:.0%}",
                '本笔收益': f"{ret:.2%}"
            })

    # 汇总指标
    summary = pd.DataFrame([{
        '代码': code,
        '最终净值': round(bt['Equity'].iloc[-1], 2),
        '累计收益率': f"{bt['Equity'].iloc[-1]/100000 - 1:.2%}",
        '基准收益': f"{bt['Base_Equity'].iloc[-1]/100000 - 1:.2%}",
        '夏普比率': round((bt['Strategy_Ret'].mean() / (bt['Strategy_Ret'].std() + 1e-8)) * np.sqrt(252), 4),
        '最大回撤': f"{((bt['Equity'] - bt['Equity'].cummax()) / bt['Equity'].cummax()).min():.2%}",
        '日胜率': f"{(bt['Strategy_Ret'] > 0).mean():.2%}"
    }])

    path = os.path.join(OUTPUT_DIR, f"report_{code}_{datetime.datetime.now().strftime('%Y%m%d')}.xlsx")
    with pd.ExcelWriter(path, engine='openpyxl') as writer:
        summary.to_excel(writer, sheet_name='汇总指标', index=False)
        bt[['日期', '收盘', 'Prob', 'Trend_Score', 'Pos', 'Strategy_Ret', 'Equity']].to_excel(
            writer, sheet_name='每日回测', index=False)
        pd.DataFrame(trade_records).to_excel(writer, sheet_name='交易记录', index=False)

    print(f"{Color.GREEN}✅ Excel 报告已导出至：{path}{Color.RESET}")


# ==================== 主菜单 ====================
if __name__ == "__main__":
    while True:
        print(f"\n{Color.BLUE}{'=' * 80}{Color.RESET}")
        print(f"{Color.BLUE}📈 股票量化策略 V22.0（增强版）{Color.RESET}")
        print(f"{Color.BLUE}🔧 8维特征 + 通用模型 + 行业因子 + 参数调优{Color.RESET}")
        print(f"{Color.BLUE}{'=' * 80}{Color.RESET}")
        print(f"{Color.YELLOW}请选择功能：{Color.RESET}")
        print(f"1. 单只股票回测")
        print(f"2. 自动选股（含新手实操建议）")
        print(f"3. 批量回测（多股票汇总）")
        print(f"4. 参数寻优（grid search 一只股票）")
        print(f"5. 策略对比（同股多参数并排）")
        print(f"6. Excel 导出（多 sheet 报告）")
        print(f"0. 退出")
        choice = input(f"{Color.YELLOW}输入数字：{Color.RESET}").strip()

        if choice == "1":
            code = input(f"{Color.YELLOW}股票代码：{Color.RESET}").strip()
            data = get_v13_data(code)
            if data is not None:
                data = engineer_v13(data, code)
                run_v13_engine(data, code)
        elif choice == "2":
            auto_select_stocks()
        elif choice == "3":
            batch_backtest()
        elif choice == "4":
            parameter_optimization()
        elif choice == "5":
            strategy_comparison()
        elif choice == "6":
            export_excel()
        elif choice == "0":
            print(f"{Color.GREEN}再见！{Color.RESET}")
            break
        else:
            print(f"{Color.RED}无效选择{Color.RESET}")