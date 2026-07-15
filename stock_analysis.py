# -*- coding: utf-8 -*-
"""
股票分析系统（终极真实版）
修复：1. 回测数据失真 2. 股价显示错误 3. 实盘交易规则
"""
import logging
import datetime
import pandas as pd
import numpy as np
import sys
import subprocess


# ===================== 基础配置 =====================
class Color:
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    RESET = '\033[0m'


# 【关键】实盘交易参数（A股真实规则）
TRADING_RULES = {
    'slipage': 0.001,  # 滑点：0.1%（买高0.1%，卖低0.1%）
    'commission_rate': 0.0003,  # 佣金率：0.03%（最低5元）
    'stamp_tax': 0.001,  # 印花税：0.1%（卖出时收，买入不收）
    'min_commission': 5,  # 最低佣金5元
    'stop_profit_ratio': 0.015,  # 止盈比例：1.5%
    'stop_loss_ratio': 0.02,  # 止损比例：2%
    'max_position_ratio': 0.8,  # 最大仓位比例：80%
    'limit_up_down': 0.1  # 涨跌停限制：10%（ST股0.05，这里取通用值）
}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    encoding='utf-8'
)


# ===================== 强制安装依赖 =====================
def install_dependencies():
    required_packages = ['akshare', 'scikit-learn', 'pandas', 'numpy']
    installed = True

    print(f"{Color.YELLOW}🔍 检查运行依赖...{Color.RESET}")
    for pkg in required_packages:
        try:
            __import__(pkg)
            print(f"{Color.GREEN}✅ {pkg} 已安装{Color.RESET}")
        except ImportError:
            print(f"{Color.YELLOW}⚠️ {pkg} 未安装，正在自动安装...{Color.RESET}")
            try:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", pkg, "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL
                )
                print(f"{Color.GREEN}✅ {pkg} 安装成功{Color.RESET}")
            except Exception as e:
                print(f"{Color.RED}❌ {pkg} 安装失败：{str(e)}{Color.RESET}")
                print(
                    f"{Color.RED}📢 手动安装命令：pip install {pkg} -i https://pypi.tuna.tsinghua.edu.cn/simple{Color.RESET}")
                installed = False

    if not installed:
        print(f"{Color.RED}❌ 依赖安装不完整，程序无法运行！{Color.RESET}")
        input("按回车键退出...")
        sys.exit(1)
    else:
        print(f"{Color.GREEN}✅ 所有依赖检查完成！{Color.RESET}\n")


# ===================== 核心函数：数据抓取（修复股价显示错误） =====================
# ===================== 核心函数：数据抓取（极简兼容版） =====================
def get_stock_data(symbol, start_date="20230101", is_general=False):
    """
    极简兼容版数据抓取：
    1. 直接按列索引取值，不依赖列名
    2. 兼容akshare所有版本的返回格式
    """
    try:
        import akshare as ak

        if not is_general:
            print(f"\n{Color.BLUE}[1/5] 数据提取阶段 {Color.RESET}")
            print(f"{Color.BLUE}├─ 正在提取 {symbol} {start_date} 至今的真实交易数据...{Color.RESET}")

        # 【关键】直接抓取DataFrame，按索引取值（忽略列名）
        # 抓取原始数据（不复权，真实股价）
        df_original = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            adjust="none"
        )
        # 抓取后复权数据
        df_hfq = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            adjust="hfq"
        )

        if df_original.empty or df_hfq.empty:
            logging.error(f"{symbol} 无可用数据（接口返回空）")
            if not is_general:
                print(f"{Color.RED}└─ ❌ {symbol} 无可用数据（接口返回空/代码错误）{Color.RESET}")
            return None

        # 重置索引，确保按行取数
        df_original = df_original.reset_index(drop=True)
        df_hfq = df_hfq.reset_index(drop=True)

        # 构建清洗后的数据集（直接按列索引，不看列名）
        clean_df = pd.DataFrame()

        # 日期：第0列（akshare返回的第一列固定是日期）
        clean_df['日期'] = pd.to_datetime(df_original.iloc[:, 0], errors='coerce')
        clean_df = clean_df.dropna(subset=['日期'])

        # 原始价格（真实股价）：按索引取列
        # 索引对应：1=开盘,2=最高,3=最低,4=收盘,5=成交量,8=换手率（akshare固定顺序）
        clean_df['真实_开盘'] = pd.to_numeric(df_original.iloc[:, 1], errors='coerce').fillna(0)
        clean_df['真实_最高'] = pd.to_numeric(df_original.iloc[:, 2], errors='coerce').fillna(0)
        clean_df['真实_最低'] = pd.to_numeric(df_original.iloc[:, 3], errors='coerce').fillna(0)
        clean_df['真实_收盘'] = pd.to_numeric(df_original.iloc[:, 4], errors='coerce').fillna(0)
        clean_df['真实_成交量'] = pd.to_numeric(df_original.iloc[:, 5], errors='coerce').fillna(0)
        # 换手率：部分版本在第8列，兼容处理
        if len(df_original.columns) >= 9:
            clean_df['真实_换手率'] = pd.to_numeric(df_original.iloc[:, 8], errors='coerce').fillna(0)
        else:
            clean_df['真实_换手率'] = 0

        # 复权价格（用于模型计算）：同样按索引取列
        clean_df['复权_开盘'] = pd.to_numeric(df_hfq.iloc[:, 1], errors='coerce').fillna(0)
        clean_df['复权_最高'] = pd.to_numeric(df_hfq.iloc[:, 2], errors='coerce').fillna(0)
        clean_df['复权_最低'] = pd.to_numeric(df_hfq.iloc[:, 3], errors='coerce').fillna(0)
        clean_df['复权_收盘'] = pd.to_numeric(df_hfq.iloc[:, 4], errors='coerce').fillna(0)

        # 计算涨跌停价格
        clean_df['昨日真实收盘'] = clean_df['真实_收盘'].shift(1)
        clean_df['涨停价'] = round(clean_df['昨日真实收盘'] * (1 + TRADING_RULES['limit_up_down']), 2)
        clean_df['跌停价'] = round(clean_df['昨日真实收盘'] * (1 - TRADING_RULES['limit_up_down']), 2)

        if not is_general:
            latest_real_price = clean_df['真实_收盘'].iloc[-1]
            print(
                f"{Color.GREEN}└─ ✅ 数据提取成功 | 总条数：{len(clean_df)} | 时间范围：{clean_df['日期'].min().date()} 至 {clean_df['日期'].max().date()} | 最新真实股价：{latest_real_price} 元{Color.RESET}")

        return clean_df

    except Exception as e:
        logging.error(f"{symbol} 抓取失败：{str(e)}")
        if not is_general:
            print(f"{Color.RED}└─ ❌ {symbol} 抓取失败：{str(e)}（检查网络/股票代码）{Color.RESET}")
        return None


# ===================== 核心函数：模型预测（基于复权数据，不影响真实股价） =====================
def predict_stock(df):
    df = df.copy()

    # 基于复权价格计算涨跌幅（保证趋势准确）
    df['涨跌幅'] = df['复权_收盘'].pct_change()
    df['次日涨跌幅'] = df['涨跌幅'].shift(-1)
    df['涨跌标签'] = np.where(df['次日涨跌幅'] > 0, 1, 0)

    # 特征工程（用复权数据保证趋势准确）
    df['5日涨跌幅'] = df['复权_收盘'].pct_change(5)
    df['成交量倍率'] = df['真实_成交量'] / df['真实_成交量'].rolling(5).mean()

    # RSI计算（相对强弱指数）
    def calculate_rsi(series, period=14):
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-8)
        return 100 - (100 / (1 + rs))

    df['RSI'] = calculate_rsi(df['复权_收盘'])
    df['趋势得分'] = np.where(df['复权_收盘'] > df['复权_收盘'].rolling(5).mean(), 1.0, 0.3)
    df = df.fillna(0)

    # 模型训练
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    features = ['5日涨跌幅', '成交量倍率', 'RSI', '真实_换手率']
    X = df[features]
    y = df['涨跌标签']

    # 避免数据不足导致的错误
    if len(X) < 10:
        return {
            'df': df,
            'accuracy': 0,
            'latest_prob': 0,
            'latest_trend': 0,
            'latest_rsi': 0,
            'latest_vol_ratio': 0,
            'max_drawdown': 0
        }

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)

    # 预测结果
    df['上涨概率'] = model.predict_proba(X)[:, 1]
    df['预测标签'] = model.predict(X)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    # 计算最大回撤（基于复权收益，反映真实趋势）
    df['累计收益'] = (1 + df['涨跌幅']).cumprod()
    df['峰值'] = df['累计收益'].cummax()
    df['回撤'] = (df['累计收益'] - df['峰值']) / df['峰值']
    max_drawdown = df['回撤'].min() if len(df['回撤']) > 0 else 0

    return {
        'df': df,
        'accuracy': round(accuracy, 4),
        'latest_prob': round(df['上涨概率'].iloc[-1], 4) if len(df) > 0 else 0,
        'latest_trend': df['趋势得分'].iloc[-1] if len(df) > 0 else 0,
        'latest_rsi': round(df['RSI'].iloc[-1], 1) if len(df) > 0 else 0,
        'latest_vol_ratio': round(df['成交量倍率'].iloc[-1], 2) if len(df) > 0 else 0,
        'max_drawdown': round(max_drawdown, 4)
    }


# ===================== 核心函数：真实回测（修复收益夸张问题） =====================
def backtest_strategy(df, pred_result, initial_capital=100000):
    """
    真实回测逻辑：
    1. 按买入成本价计算止盈止损
    2. 加入滑点、最低佣金、印花税
    3. 涨跌停无法买卖
    4. 仓位按真实股价计算
    """
    df = df.copy()
    capital = initial_capital  # 初始本金
    position = 0  # 持仓数量
    trade_count = 0  # 交易次数
    buy_price = 0  # 买入成本价（关键）
    daily_asset = []  # 每日资产（用于计算最大回撤）
    trade_records = []  # 交易记录

    # 遍历每个交易日
    for idx, row in df.iterrows():
        if idx == 0:
            daily_asset.append(capital)
            continue

        current_date = row['日期']
        real_close = row['真实_收盘']
        real_open = row['真实_开盘']
        limit_up = row['涨停价']
        limit_down = row['跌停价']
        up_prob = row['上涨概率']

        # ========== 卖出逻辑（核心：按买入成本价止盈止损） ==========
        if position > 0 and buy_price > 0:
            # 跌停无法卖出
            if real_close <= limit_down:
                daily_asset.append(capital + position * real_close)
                continue

            # 计算真实盈亏比例（基于买入成本价）
            current_profit_ratio = (real_close - buy_price) / buy_price

            # 止盈条件：达到止盈比例
            if current_profit_ratio >= TRADING_RULES['stop_profit_ratio']:
                # 卖出滑点：卖低0.1%
                sell_price = round(real_close * (1 - TRADING_RULES['slipage']), 2)
                # 计算卖出金额
                sell_amount = position * sell_price
                # 手续费：佣金（最低5元）+ 印花税
                commission = max(sell_amount * TRADING_RULES['commission_rate'], TRADING_RULES['min_commission'])
                stamp_tax = sell_amount * TRADING_RULES['stamp_tax']
                total_fee = commission + stamp_tax
                # 实际到账金额
                capital += sell_amount - total_fee
                # 记录交易
                trade_records.append({
                    '日期': current_date,
                    '操作': '卖出',
                    '价格': sell_price,
                    '数量': position,
                    '手续费': total_fee,
                    '盈亏': sell_amount - buy_price * position - total_fee
                })
                # 清空仓位
                position = 0
                buy_price = 0
                trade_count += 1

            # 止损条件：达到止损比例
            elif current_profit_ratio <= -TRADING_RULES['stop_loss_ratio']:
                # 卖出滑点：卖低0.1%
                sell_price = round(real_close * (1 - TRADING_RULES['slipage']), 2)
                # 计算手续费
                sell_amount = position * sell_price
                commission = max(sell_amount * TRADING_RULES['commission_rate'], TRADING_RULES['min_commission'])
                stamp_tax = sell_amount * TRADING_RULES['stamp_tax']
                total_fee = commission + stamp_tax
                # 实际到账金额
                capital += sell_amount - total_fee
                # 记录交易
                trade_records.append({
                    '日期': current_date,
                    '操作': '卖出',
                    '价格': sell_price,
                    '数量': position,
                    '手续费': total_fee,
                    '盈亏': sell_amount - buy_price * position - total_fee
                })
                # 清空仓位
                position = 0
                buy_price = 0
                trade_count += 1

        # ========== 买入逻辑（核心：真实仓位+涨跌停限制） ==========
        if position == 0 and up_prob >= 0.5:
            # 涨停无法买入
            if real_open >= limit_up:
                daily_asset.append(capital)
                continue

            # 买入滑点：买高0.1%
            buy_price = round(real_open * (1 + TRADING_RULES['slipage']), 2)
            # 计算可买数量（最大80%仓位，取整，A股100股为1手）
            available_capital = capital * TRADING_RULES['max_position_ratio']
            buy_quantity = int((available_capital / buy_price) // 100 * 100)  # 整手买入
            if buy_quantity < 100:  # 最少买1手
                daily_asset.append(capital)
                buy_price = 0
                continue

            # 计算买入成本：本金 + 佣金（无印花税）
            buy_amount = buy_quantity * buy_price
            commission = max(buy_amount * TRADING_RULES['commission_rate'], TRADING_RULES['min_commission'])
            total_cost = buy_amount + commission
            # 扣减本金
            capital -= total_cost
            # 记录持仓
            position = buy_quantity
            # 记录交易
            trade_records.append({
                '日期': current_date,
                '操作': '买入',
                '价格': buy_price,
                '数量': buy_quantity,
                '手续费': commission,
                '盈亏': 0
            })
            trade_count += 1

        # 记录每日资产
        current_asset = capital + (position * real_close if position > 0 else 0)
        daily_asset.append(current_asset)

    # 最终清仓（回测结束时卖出所有持仓）
    if position > 0 and buy_price > 0:
        sell_price = round(df.iloc[-1]['真实_收盘'] * (1 - TRADING_RULES['slipage']), 2)
        sell_amount = position * sell_price
        commission = max(sell_amount * TRADING_RULES['commission_rate'], TRADING_RULES['min_commission'])
        stamp_tax = sell_amount * TRADING_RULES['stamp_tax']
        total_fee = commission + stamp_tax
        capital += sell_amount - total_fee
        trade_records.append({
            '日期': df.iloc[-1]['日期'],
            '操作': '最终清仓',
            '价格': sell_price,
            '数量': position,
            '手续费': total_fee,
            '盈亏': sell_amount - buy_price * position - total_fee
        })
        trade_count += 1
        position = 0

    # 计算回测指标
    final_capital = round(capital, 2)
    total_return = round((final_capital - initial_capital) / initial_capital * 100, 2)

    # 基准收益（买入持有真实股价）
    first_close = df['真实_收盘'].iloc[0]
    last_close = df['真实_收盘'].iloc[-1]
    benchmark_return = round((last_close - first_close) / first_close * 100, 2)
    benchmark_capital = round(initial_capital * (1 + benchmark_return / 100), 2)
    excess_return = round(total_return - benchmark_return, 2)

    # 最大回撤（真实资产波动）
    if len(daily_asset) > 0:
        daily_asset_series = pd.Series(daily_asset)
        running_max = daily_asset_series.cummax()
        drawdown = (running_max - daily_asset_series) / running_max
        max_drawdown = round(drawdown.max() * 100, 2)
    else:
        max_drawdown = 0

    # 夏普比率（年化）
    if len(daily_asset) > 1:
        daily_returns = pd.Series(daily_asset).pct_change().dropna()
        sharpe_ratio = round(daily_returns.mean() / (daily_returns.std() + 1e-8) * np.sqrt(252), 4)
        win_rate = round(len(daily_returns[daily_returns > 0]) / len(daily_returns) * 100, 2)
    else:
        sharpe_ratio = 0
        win_rate = 0

    # 平均持仓天数
    avg_hold_days = round(len(df) / trade_count, 1) if trade_count > 0 else 0

    return {
        'final_capital': final_capital,
        'total_return': total_return,
        'benchmark_capital': benchmark_capital,
        'benchmark_return': benchmark_return,
        'excess_return': excess_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'win_rate': win_rate,
        'trade_count': trade_count,
        'avg_hold_days': avg_hold_days,
        'current_position': "持仓中（80%仓位）" if position > 0 else "空仓",
        'trade_records': trade_records  # 交易记录，可查看每笔买卖
    }


# ===================== 核心函数：自动选股（显示真实股价） =====================
def auto_select_stocks(stock_codes=["300750", "002415", "601868"]):
    print(f"\n{Color.PURPLE}===== 自动选股开始（真实股价） ====={Color.RESET}")
    selection_results = []

    for code in stock_codes:
        df = get_stock_data(code, is_general=True)
        if df is None or len(df) < 100:
            continue

        pred_result = predict_stock(df)
        if pred_result['latest_prob'] >= 0.5:
            # 【关键】所有价格用真实股价，而非复权价
            latest_real_price = df['真实_收盘'].iloc[-1]
            latest_date = df['日期'].iloc[-1].strftime('%Y-%m-%d')

            selection_results.append({
                '代码': code,
                '最新日期': latest_date,
                '最新真实股价': round(latest_real_price, 2),  # 显示真实股价
                '上涨概率': f"{round(pred_result['latest_prob'] * 100, 2)}%",
                '趋势得分': pred_result['latest_trend'],
                'RSI': pred_result['latest_rsi'],
                '成交量倍率': pred_result['latest_vol_ratio'],
                '最大回撤': f"{round(pred_result['max_drawdown'] * 100, 2)}%",
                '预测准确率': f"{round(pred_result['accuracy'] * 100, 2)}%"
            })

    if selection_results:
        print(f"\n{Color.BLUE}===== 选股结果（真实股价） ====={Color.RESET}")
        result_df = pd.DataFrame(selection_results)
        print(result_df.to_string(index=False))

        # 保存结果（真实股价）
        save_path = f"选股结果_真实股价_{datetime.datetime.now().strftime('%Y%m%d')}.csv"
        result_df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"\n{Color.GREEN}✅ 选股结果已保存至：{save_path}{Color.RESET}")
    else:
        print(f"{Color.YELLOW}⚠️  无符合条件的股票{Color.RESET}")

    return selection_results


# ===================== 核心函数：新手实操建议（基于真实股价） =====================
def generate_trade_advice(selection_results):
    print("\n" + "=" * 80)
    print(Color.PURPLE + "📝 新手实操交易建议（基于真实股价）" + Color.RESET)
    print("=" * 80)
    print(Color.YELLOW + "💡 新手提示：以下价格均为实盘真实参考价！" + Color.RESET)
    print("-" * 80)

    if not selection_results:
        print(f"{Color.YELLOW}⚠️  无选股结果，无法生成建议{Color.RESET}")
        return selection_results

    for stock in selection_results:
        code = stock['代码']
        latest_price = stock['最新真实股价']  # 用真实股价计算
        prob = float(stock['上涨概率'].replace('%', '')) / 100
        trend_score = stock['趋势得分']

        # 基于真实股价计算挂单价格
        buy_upper = round(latest_price * 1.01, 2)
        buy_lower = round(latest_price * 0.985, 2)
        best_buy = round((buy_upper + buy_lower) / 2, 2)
        stop_profit_conservative = round(latest_price * 1.02, 2)
        stop_profit_aggressive = round(latest_price * 1.03, 2)
        stop_loss = round(latest_price * 0.98, 2)

        # 仓位建议（新手友好）
        if prob > 0.6 and trend_score == 1.0:
            position = "建议总仓位：10%（10万本金最多买1万）"
        elif prob > 0.5 and trend_score == 1.0:
            position = "建议总仓位：5%（轻仓试错，别重仓）"
        else:
            position = "建议总仓位：0%（信号弱，观望）"

        print(f"\n{Color.BLUE}【标的：{code}】{Color.RESET}")
        print(Color.CYAN + "1. 买入挂单（下1个交易日）：" + Color.RESET)
        print(f"   ├─ 挂单上限：{Color.GREEN}{buy_upper} 元{Color.RESET}（别高于这个价买，避免追高）")
        print(f"   ├─ 挂单下限：{Color.YELLOW}{buy_lower} 元{Color.RESET}（跌到这个价附近再买）")
        print(f"   └─ 最优挂单：{Color.CYAN}{best_buy} 元{Color.RESET}（中间价，不用纠结几分钱）")

        print(Color.CYAN + "2. 卖出条件（持有期间）：" + Color.RESET)
        print(f"   ├─ 1. {Color.GREEN}保守止盈：涨到 {stop_profit_conservative} 元，卖50%仓位；{Color.RESET}")
        print(f"   ├─ 2. {Color.GREEN}激进止盈：涨到 {stop_profit_aggressive} 元，卖剩余50%；{Color.RESET}")
        print(f"   ├─ 3. {Color.RED}止损离场：跌到 {stop_loss} 元，无条件全卖（新手别扛亏）；{Color.RESET}")
        print(f"   ├─ 4. 时间止损：持有3天没涨到止盈价，无论盈亏都卖；")
        print(f"   └─ 5. 信号消失：次日上涨概率<50%，立即卖出。")

        print(Color.CYAN + "3. 仓位控制（新手必看）：" + Color.RESET)
        print(f"   └─ {Color.PURPLE}{position}{Color.RESET}")

        print(Color.CYAN + "4. 新手操作步骤：" + Color.RESET)
        print(f"   ├─ 步骤1：次日9:25集合竞价结束后，看价格是否在 {buy_lower}-{buy_upper} 之间；")
        print(f"   ├─ 步骤2：在区间内就挂最优价买入，超出区间就放弃；")
        print(f"   ├─ 步骤3：买入后在交易软件设置止盈止损提醒；")
        print(f"   └─ 步骤4：触发任何卖出条件，立即执行，别犹豫！")

    # 保存建议（真实股价）
    save_path = f"新手实操建议_真实股价_{datetime.datetime.now().strftime('%Y%m%d')}.csv"
    pd.DataFrame(selection_results).to_csv(save_path, index=False, encoding='utf-8-sig')
    print("\n" + Color.GREEN + f"✅ 新手实操建议已保存至：{save_path}" + Color.RESET)
    print(Color.RED + "⚠️  风险提示：仅为技术参考，不构成投资建议！新手小仓位试错！" + Color.RESET)
    print("=" * 80)

    return selection_results


# ===================== 主函数（用户交互） =====================
def main():
    print(f"{Color.PURPLE}===== 股票分析系统（真实版） ====={Color.RESET}")
    print(f"{Color.BLUE}📌 修复：1. 真实股价显示 2. 实盘回测规则 3. 无夸张收益{Color.RESET}\n")

    while True:
        try:
            choice = input(f"请选择功能：\n1. 单只股票真实回测\n2. 自动选股+真实股价+实操建议\n3. 退出\n输入数字：")

            if choice == "1":
                code = input("输入6位股票代码（如600759）：").strip()
                if len(code) != 6 or not code.isdigit():
                    print(f"{Color.RED}❌ 代码格式错误！必须是6位纯数字{Color.RESET}")
                    continue
                df = get_stock_data(code)
                if df is None:
                    continue

                # 预测+真实回测
                pred_result = predict_stock(df)
                backtest_result = backtest_strategy(df, pred_result)

                # 打印真实回测报告
                print(f"\n{Color.BLUE}===== 真实回测报告（A股实盘规则） ====={Color.RESET}")
                print(f"{Color.CYAN}【基础信息】{Color.RESET}")
                print(f"├─ 初始本金：100,000.00 元")
                print(f"├─ 测试周期：{df['日期'].min().date()} 至 {df['日期'].max().date()}（共{len(df)} 个交易日）")
                print(f"├─ 交易成本：佣金0.03%（最低5元）+ 印花税0.1%（卖出）+ 滑点0.1%")
                print(f"└─ 涨跌停限制：±10%（无法买卖）")

                print(f"\n{Color.CYAN}【收益对比（真实股价）】{Color.RESET}")
                print(
                    f"├─ 策略最终资产：{backtest_result['final_capital']} 元 | 累计收益率：{backtest_result['total_return']}%")
                print(
                    f"├─ 基准（买入持有）：{backtest_result['benchmark_capital']} 元 | 累计收益率：{backtest_result['benchmark_return']}%")
                excess_tag = "（跑赢基准）" if backtest_result['excess_return'] > 0 else "（跑输基准）"
                print(f"└─ 策略超额收益：{backtest_result['excess_return']}% {excess_tag}")

                print(f"\n{Color.CYAN}【风险指标（真实波动）】{Color.RESET}")
                print(f"├─ 夏普比率：{backtest_result['sharpe_ratio']} | 注释：>1=合格，>2=优秀，<0=不如存银行")
                print(f"├─ 最大回撤：{backtest_result['max_drawdown']}% | 注释：<20%为佳")
                print(f"└─ 日胜率：{backtest_result['win_rate']}% | 注释：>50%为佳")

                print(f"\n{Color.CYAN}【交易行为（真实操作）】{Color.RESET}")
                print(f"├─ 总交易次数：{backtest_result['trade_count']} 次 | 注释：次数越少，手续费损耗越小")
                print(f"├─ 平均持仓天数：{backtest_result['avg_hold_days']} 天/次")
                print(f"└─ 当前持仓状态：{backtest_result['current_position']}")

                # 可选：打印交易记录
                show_trades = input(f"\n是否查看详细交易记录？（y/n）：").strip().lower()
                if show_trades == 'y' and backtest_result['trade_records']:
                    print(f"\n{Color.BLUE}===== 详细交易记录 ====={Color.RESET}")
                    trade_df = pd.DataFrame(backtest_result['trade_records'])
                    trade_df['日期'] = trade_df['日期'].dt.strftime('%Y-%m-%d')
                    print(trade_df.to_string(index=False))

            elif choice == "2":
                custom_codes = input("输入待筛选股票代码（多个用逗号分隔，默认300750,002415,601868）：").strip()
                stock_codes = [c.strip() for c in custom_codes.split(',')] if custom_codes else ["300750", "002415",
                                                                                                 "601868"]
                stock_codes = [c for c in stock_codes if len(c) == 6 and c.isdigit()]
                if not stock_codes:
                    print(f"{Color.RED}❌ 无有效股票代码，使用默认代码{Color.RESET}")
                    stock_codes = ["300750", "002415", "601868"]

                # 选股+生成建议（真实股价）
                results = auto_select_stocks(stock_codes)
                results = generate_trade_advice(results)

            elif choice == "3":
                print(f"{Color.GREEN}✅ 退出系统，投资有风险，入市需谨慎！{Color.RESET}")
                input("按回车键退出...")
                break

            else:
                print(f"{Color.RED}❌ 输入错误！请输入1、2或3{Color.RESET}")

        except Exception as e:
            print(f"{Color.RED}❌ 程序出错：{str(e)}{Color.RESET}")
            input("按回车键继续...")


# ===================== 启动程序 =====================
if __name__ == "__main__":
    install_dependencies()

    try:
        import akshare
        import sklearn
    except ImportError as e:
        print(f"{Color.RED}❌ 依赖导入失败：{str(e)}{Color.RESET}")
        input("按回车键退出...")
        sys.exit(1)

    main()