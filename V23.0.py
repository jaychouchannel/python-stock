# -*- coding: utf-8 -*-
"""
股票分析系统（修复numpy cummax报错版）
解决 'numpy.ndarray' object has no attribute 'cummax' 问题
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


# ===================== 核心函数：数据抓取 =====================
def get_stock_data(symbol, start_date="20230101", is_general=False):
    try:
        import akshare as ak

        if not is_general:
            print(f"\n{Color.BLUE}[1/5] 数据提取阶段 {Color.RESET}")
            print(f"{Color.BLUE}├─ 正在提取 {symbol} {start_date} 至今的后复权数据...{Color.RESET}")

        df = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            adjust="hfq"
        )

        if df.empty:
            logging.error(f"{symbol} 无可用数据")
            if not is_general:
                print(f"{Color.RED}└─ ❌ {symbol} 无可用数据（代码错误/停牌）{Color.RESET}")
            return None

        # 动态列映射
        col_names = df.columns.tolist()
        key_mapping = {}
        date_cols = [col for col in col_names if '日期' in col or '时间' in col]
        key_mapping['日期'] = date_cols[0] if date_cols else col_names[0]

        price_cols = {'开盘': '开盘', '最高': '最高', '最低': '最低', '收盘': '收盘'}
        for target, kw in price_cols.items():
            match = [col for col in col_names if kw in col]
            key_mapping[target] = match[0] if match else None

        vol_cols = [col for col in col_names if '成交量' in col]
        key_mapping['成交量'] = vol_cols[0] if vol_cols else None
        turnover_cols = [col for col in col_names if '换手率' in col]
        key_mapping['换手率'] = turnover_cols[0] if turnover_cols else None

        # 数据清洗
        clean_df = pd.DataFrame()
        clean_df['日期'] = df[key_mapping['日期']].astype(str)
        clean_df['日期'] = pd.to_datetime(clean_df['日期'], errors='coerce')
        clean_df = clean_df.dropna(subset=['日期'])

        for col in ['开盘', '最高', '最低', '收盘', '成交量']:
            if key_mapping[col]:
                clean_df[col] = pd.to_numeric(df[key_mapping[col]], errors='coerce').fillna(0)
            else:
                clean_df[col] = 0

        clean_df['换手率'] = pd.to_numeric(df[key_mapping['换手率']], errors='coerce').fillna(0) if key_mapping[
            '换手率'] else 0

        if not is_general:
            print(
                f"{Color.GREEN}└─ ✅ 数据提取成功 | 总条数：{len(clean_df)} | 时间范围：{clean_df['日期'].min().date()} 至 {clean_df['日期'].max().date()}{Color.RESET}")

        return clean_df

    except Exception as e:
        logging.error(f"{symbol} 抓取失败：{str(e)}")
        if not is_general:
            print(f"{Color.RED}└─ ❌ 抓取失败：{str(e)}（检查代码/网络）{Color.RESET}")
        return None


# ===================== 核心函数：模型预测 =====================
def predict_stock(df):
    df = df.copy()
    df['涨跌幅'] = df['收盘'].pct_change()
    df['次日涨跌幅'] = df['涨跌幅'].shift(-1)
    df['涨跌标签'] = np.where(df['次日涨跌幅'] > 0, 1, 0)

    df['5日涨跌幅'] = df['收盘'].pct_change(5)
    df['成交量倍率'] = df['成交量'] / df['成交量'].rolling(5).mean()
    df['RSI'] = pd.Series(100 - (100 / (1 + df['涨跌幅'].rolling(14).apply(
        lambda x: ((x[x > 0].sum()) / 14) / ((-x[x < 0].sum()) / 14 + 1e-8)))))
    df['趋势得分'] = np.where(df['收盘'] > df['收盘'].rolling(5).mean(), 1.0, 0.3)
    df = df.fillna(0)

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    features = ['5日涨跌幅', '成交量倍率', 'RSI', '换手率']
    X = df[features]
    y = df['涨跌标签']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)

    df['上涨概率'] = model.predict_proba(X)[:, 1]
    df['预测标签'] = model.predict(X)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    # 计算最大回撤（兼容空数据）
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


# ===================== 核心函数：策略回测（修复cummax报错核心） =====================
def backtest_strategy(df, initial_capital=100000, trade_cost=0.0012):
    df = df.copy()
    capital = initial_capital
    position = 0
    trade_count = 0
    daily_profit = []

    stop_profit_ratio = 0.015
    stop_loss_ratio = 0.02

    for idx, row in df.iterrows():
        if idx == len(df) - 1:
            break

        # 开仓
        if row['上涨概率'] >= 0.5 and position == 0:
            position = int((capital * 0.8) / row['收盘'])
            capital -= position * row['收盘'] * trade_cost
            trade_count += 1

        # 平仓
        elif position > 0:
            current_profit_ratio = (row['收盘'] - df.loc[idx - 1, '收盘']) / df.loc[idx - 1, '收盘']
            if current_profit_ratio >= stop_profit_ratio or current_profit_ratio <= -stop_loss_ratio:
                capital += position * row['收盘']
                capital -= position * row['收盘'] * trade_cost
                position = 0
                trade_count += 1

        # 每日收益
        daily_value = capital + (position * row['收盘'] if position > 0 else 0)
        daily_profit.append((daily_value - initial_capital) / initial_capital)

    # 清仓
    if position > 0:
        capital += position * df.iloc[-1]['收盘']
        capital -= position * df.iloc[-1]['收盘'] * trade_cost

    # 基准收益
    benchmark_return = (df.iloc[-1]['收盘'] - df.iloc[0]['收盘']) / df.iloc[0]['收盘'] if len(df) > 0 else 0
    benchmark_capital = initial_capital * (1 + benchmark_return)

    # ========== 修复cummax报错的核心代码 ==========
    # 1. 处理空的daily_profit（无交易时）
    if not daily_profit:
        sharpe_ratio = 0.0
        max_drawdown = 0.0
        win_rate = 0.0
    else:
        daily_profit_arr = np.array(daily_profit)
        # 2. 计算夏普比率（避免除以0）
        sharpe_ratio = np.mean(daily_profit_arr) / (np.std(daily_profit_arr) + 1e-8) * np.sqrt(252)
        # 3. 计算最大回撤（先转成pandas Series，兼容空数据）
        daily_profit_series = pd.Series(daily_profit_arr)
        cum_profit = daily_profit_series.cumsum()  # 累计收益
        running_max = cum_profit.cummax()  # 累计最大值（Series支持cummax）
        drawdown = running_max - cum_profit  # 回撤
        max_drawdown = drawdown.max() if len(drawdown) > 0 else 0.0
        # 4. 计算胜率
        win_rate = len(daily_profit_arr[daily_profit_arr > 0]) / len(daily_profit_arr)

    avg_hold_days = len(df) / trade_count if trade_count > 0 else 0

    return {
        'final_capital': round(capital, 2),
        'total_return': round((capital - initial_capital) / initial_capital * 100, 2),
        'benchmark_capital': round(benchmark_capital, 2),
        'benchmark_return': round(benchmark_return * 100, 2),
        'excess_return': round(((capital - initial_capital) / initial_capital - benchmark_return) * 100, 2),
        'sharpe_ratio': round(sharpe_ratio, 4),
        'max_drawdown': round(max_drawdown * 100, 2),  # 转百分比
        'win_rate': round(win_rate * 100, 2),
        'trade_count': trade_count,
        'avg_hold_days': round(avg_hold_days, 1),
        'current_position': "持仓中（80%仓位）" if position > 0 else "空仓"
    }


# ===================== 核心函数：自动选股 =====================
def auto_select_stocks(stock_codes=["300750", "002415", "601868"]):
    print(f"\n{Color.PURPLE}===== 自动选股开始 ====={Color.RESET}")
    selection_results = []

    for code in stock_codes:
        df = get_stock_data(code, is_general=True)
        if df is None or len(df) < 100:
            continue

        pred_result = predict_stock(df)
        if pred_result['latest_prob'] >= 0.5:
            selection_results.append({
                '代码': code,
                '最新日期': df['日期'].iloc[-1].strftime('%Y-%m-%d'),
                '最新价': round(df['收盘'].iloc[-1], 2),
                '上涨概率': f"{round(pred_result['latest_prob'] * 100, 2)}%",
                '趋势得分': pred_result['latest_trend'],
                'RSI': pred_result['latest_rsi'],
                '成交量倍率': pred_result['latest_vol_ratio'],
                '最大回撤': f"{round(pred_result['max_drawdown'] * 100, 2)}%",
                '预测准确率': f"{round(pred_result['accuracy'] * 100, 2)}%"
            })

    if selection_results:
        print(f"\n{Color.BLUE}===== 选股结果 ====={Color.RESET}")
        result_df = pd.DataFrame(selection_results)
        print(result_df.to_string(index=False))

        save_path = f"选股结果_{datetime.datetime.now().strftime('%Y%m%d')}.csv"
        result_df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"\n{Color.GREEN}✅ 选股结果已保存至：{save_path}{Color.RESET}")
    else:
        print(f"{Color.YELLOW}⚠️  无符合条件的股票{Color.RESET}")

    return selection_results


# ===================== 核心函数：新手实操建议 =====================
def generate_trade_advice(selection_results):
    print("\n" + "=" * 80)
    print(Color.PURPLE + "📝 新手实操交易建议（下1-3个交易日）" + Color.RESET)
    print("=" * 80)
    print(Color.YELLOW + "💡 新手提示：以下价格均为参考，实盘需结合当日集合竞价调整！" + Color.RESET)
    print("-" * 80)

    if not selection_results:
        print(f"{Color.YELLOW}⚠️  无选股结果，无法生成建议{Color.RESET}")
        return selection_results

    for stock in selection_results:
        code = stock['代码']
        latest_price = stock['最新价']
        prob = float(stock['上涨概率'].replace('%', '')) / 100
        trend_score = stock['趋势得分']

        buy_upper = round(latest_price * 1.01, 2)
        buy_lower = round(latest_price * 0.985, 2)
        best_buy = round((buy_upper + buy_lower) / 2, 2)
        stop_profit_conservative = round(latest_price * 1.02, 2)
        stop_profit_aggressive = round(latest_price * 1.03, 2)
        stop_loss = round(latest_price * 0.98, 2)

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

    save_path = f"新手实操建议_{datetime.datetime.now().strftime('%Y%m%d')}.csv"
    pd.DataFrame(selection_results).to_csv(save_path, index=False, encoding='utf-8-sig')
    print("\n" + Color.GREEN + f"✅ 新手实操建议已保存至：{save_path}{Color.RESET}")
    print(Color.RED + "⚠️  风险提示：仅为技术参考，不构成投资建议！新手小仓位试错！" + Color.RESET)
    print("=" * 80)

    return selection_results


# ===================== 主函数 =====================
def main():
    print(f"{Color.PURPLE}===== 股票分析系统（修复版） ====={Color.RESET}")
    print(f"{Color.BLUE}📌 已修复 'numpy.ndarray' object has no attribute 'cummax' 报错{Color.RESET}\n")

    while True:
        try:
            choice = input(f"请选择功能：\n1. 单只股票回测\n2. 自动选股+新手实操建议\n3. 退出\n输入数字：")

            if choice == "1":
                code = input("输入6位股票代码（如600519）：").strip()
                if len(code) != 6 or not code.isdigit():
                    print(f"{Color.RED}❌ 代码格式错误！必须是6位纯数字{Color.RESET}")
                    continue
                df = get_stock_data(code)
                if df is None:
                    continue

                pred_result = predict_stock(df)
                backtest_result = backtest_strategy(pred_result['df'])

                print(f"\n{Color.BLUE}===== 回测报告 ====={Color.RESET}")
                print(f"{Color.CYAN}【基础信息】{Color.RESET}")
                print(f"├─ 初始本金：100,000.00 元")
                print(f"├─ 测试周期：{df['日期'].min().date()} 至 {df['日期'].max().date()}（共{len(df)} 个交易日）")
                print(f"└─ 交易成本：0.12%/次（印花税+佣金）")

                print(f"\n{Color.CYAN}【收益对比】{Color.RESET}")
                print(
                    f"├─ 策略最终资产：{backtest_result['final_capital']} 元 | 累计收益率：{backtest_result['total_return']}%")
                print(
                    f"├─ 基准（买入持有）：{backtest_result['benchmark_capital']} 元 | 累计收益率：{backtest_result['benchmark_return']}%")
                excess_tag = "（跑赢基准）" if backtest_result['excess_return'] > 0 else "（跑输基准）"
                print(f"└─ 策略超额收益：{backtest_result['excess_return']}% {excess_tag}")

                print(f"\n{Color.CYAN}【风险指标】{Color.RESET}")
                print(f"├─ 夏普比率：{backtest_result['sharpe_ratio']} | 注释：>1=合格，>2=优秀，<0=不如存银行")
                print(f"├─ 最大回撤：{backtest_result['max_drawdown']}% | 注释：<20%为佳")
                print(f"└─ 日胜率：{backtest_result['win_rate']}% | 注释：>50%为佳")

                print(f"\n{Color.CYAN}【交易行为】{Color.RESET}")
                print(f"├─ 总交易次数：{backtest_result['trade_count']} 次 | 注释：次数越少，手续费损耗越小")
                print(f"├─ 平均持仓天数：{backtest_result['avg_hold_days']} 天/次")
                print(f"└─ 当前持仓状态：{backtest_result['current_position']}")

            elif choice == "2":
                custom_codes = input("输入待筛选股票代码（多个用逗号分隔，默认300750,002415,601868）：").strip()
                stock_codes = [c.strip() for c in custom_codes.split(',')] if custom_codes else ["300750", "002415",
                                                                                                 "601868"]
                stock_codes = [c for c in stock_codes if len(c) == 6 and c.isdigit()]
                if not stock_codes:
                    print(f"{Color.RED}❌ 无有效股票代码，使用默认代码{Color.RESET}")
                    stock_codes = ["300750", "002415", "601868"]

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