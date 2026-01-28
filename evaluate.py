import argparse
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from env import StockTradingEnv
from dqn import DQN
import yfinance as yf
import os
import sys

def load_data(ticker='TSM', period='10y'):
    df = yf.download(ticker, period=period, auto_adjust=True)
    df = df[['Close']].dropna()
    return df

def to_period(user_input):
    s = user_input.strip()
    if s == "":
        return "2y"
    if s.isdigit():
        return f"{s}y"
    try:
        f = float(s)
        if f.is_integer():
            return f"{int(f)}y"
    except Exception:
        pass
    return s

def evaluate(args):
    df = load_data(args.ticker, period=args.period)
    split_idx = int(len(df) * args.train_frac)
    test_df = df.iloc[split_idx:].reset_index(drop=True)

    env = StockTradingEnv(test_df, initial_cash=args.initial_cash, max_shares=args.max_shares)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dim = 6
    n_actions = 3

    net = DQN(state_dim, n_actions, hidden=args.hidden).to(device)
    net.load_state_dict(torch.load(args.model_path, map_location=device))
    net.eval()

    state = env.reset(0)
    actions = []
    values = []

    while True:
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            q = net(s)
            action = int(torch.argmax(q, dim=1).item())

        actions.append(action)

        next_state, reward, done, _ = env.step(action)

        values.append(env.portfolio_value)

        state = next_state
        if done:
            break

    bh_cash = float(args.initial_cash)
    start_price = float(test_df['Close'].iloc[0])
    bh_shares = int(bh_cash / start_price)
    bh_start_cash_remain = bh_cash - bh_shares * start_price
    close_values = test_df['Close'].values[:len(values)]
    bh_value = bh_start_cash_remain + bh_shares * close_values

    os.makedirs(args.output_dir, exist_ok=True)

    days = range(len(values))
    plt.figure(figsize=(10,5))
    plt.plot(days, values, label='DQN portfolio value')
    plt.plot(days, bh_value[:len(values)], label='Buy & Hold')
    plt.ylabel('Portfolio Value')
    plt.xlabel('Step')
    plt.legend()
    plt.title(f'Evaluation DQN vs Buy&Hold ({args.ticker})')
    plt.savefig(os.path.join(args.output_dir, 'evaluation_portfolio.png'))
    plt.close()

    price = test_df['Close'].values[:len(actions)]
    buy_idx = [i for i,a in enumerate(actions) if a==1]
    sell_idx = [i for i,a in enumerate(actions) if a==2]

    plt.figure(figsize=(12,5))
    plt.plot(price, label='Close', linewidth=1)
    if buy_idx:
        plt.scatter(buy_idx, price[buy_idx], marker='^', color='green', s=140, edgecolors='k', zorder=5, label='Buy')
    if sell_idx:
        plt.scatter(sell_idx, price[sell_idx], marker='v', color='red', s=140, edgecolors='k', zorder=5, label='Sell')
    plt.legend()
    plt.title('Price and Actions')
    plt.xlabel('Step')
    plt.ylabel('Price')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'actions_on_price.png'))
    plt.close()

    np.save(os.path.join(args.output_dir, 'values.npy'), np.array(values))
    np.save(os.path.join(args.output_dir, 'actions.npy'), np.array(actions))
    np.save(os.path.join(args.output_dir, 'bh_value.npy'), np.array(bh_value[:len(values)]))

    if args.show:
        plt.figure(figsize=(10,5))
        plt.plot(days, values, label='DQN portfolio value')
        plt.plot(days, bh_value[:len(values)], label='Buy & Hold')
        plt.legend()
        plt.title(f'Evaluation DQN vs Buy&Hold ({args.ticker})')
        plt.show()

        plt.figure(figsize=(12,5))
        plt.plot(price, label='Close', linewidth=1)
        if buy_idx:
            plt.scatter(buy_idx, price[buy_idx], marker='^', color='green', s=140, edgecolors='k')
        if sell_idx:
            plt.scatter(sell_idx, price[sell_idx], marker='v', color='red', s=140, edgecolors='k')
        plt.legend()
        plt.title('Price and Actions')
        plt.show()

    print("Evaluation saved to", args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="AAPL") # 股票代碼
    parser.add_argument("--period", default="2y") # 資料期間
    parser.add_argument("--train_frac", type=float, default=0.8) # 訓練資料比例
    parser.add_argument("--initial_cash", type=float, default=20000) # 初始資金
    parser.add_argument("--max_shares", type=int, default=10) # 最大持股數
    parser.add_argument("--model_path", default="models/policy_net.pth") # 模型路徑
    parser.add_argument("--output_dir", default="outputs") # 輸出目錄
    parser.add_argument("--hidden", type=int, default=128) # 隱藏層大小
    parser.add_argument("--interactive", action="store_true") # 互動式輸入
    parser.add_argument("--show", action="store_true") # 顯示圖表
    args = parser.parse_args()

    if args.interactive and sys.stdin.isatty():
        ticker_in = input(f"Ticker (e.g. AAPL) [{args.ticker}]: ").strip() or args.ticker
        period_in = input(f"Period (years or period string, e.g. 2 or '6mo' or '2y') [{args.period}]: ").strip() or args.period
        args.ticker = ticker_in.upper()
        args.period = to_period(period_in)

    evaluate(args)
