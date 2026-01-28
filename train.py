import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from dqn import DQN
from replay import ReplayBuffer
from env import StockTradingEnv
import yfinance as yf
import random
import os
import sys

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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

def train(args):
    set_seed(args.seed)
    df = load_data(args.ticker, period=args.period)
    split_idx = int(len(df) * args.train_frac)
    train_df = df.iloc[:split_idx].reset_index(drop=True)

    env = StockTradingEnv(train_df, initial_cash=args.initial_cash, max_shares=args.max_shares)

    example_obs = env.reset()
    state_dim = int(example_obs.shape[0])
    n_actions = 3

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    policy_net = DQN(state_dim, n_actions, hidden=args.hidden).to(device)
    target_net = DQN(state_dim, n_actions, hidden=args.hidden).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    optimizer = optim.Adam(policy_net.parameters(), lr=args.lr)
    replay = ReplayBuffer(capacity=args.replay_size)

    eps = args.eps_start
    eps_decay = (args.eps_start - args.eps_final) / max(1, args.eps_decay_steps)

    episode_rewards = []
    total_steps = 0

    for ep in range(args.episodes):
        state = env.reset()
        ep_reward = 0.0
        while True:
            total_steps += 1
            if random.random() < eps:
                action = random.randrange(n_actions)
            else:
                with torch.no_grad():
                    s = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                    q = policy_net(s)
                    action = int(torch.argmax(q, dim=1).item())

            next_state, reward, done, _ = env.step(action)
            replay.push(state, action, float(reward), next_state, bool(done))
            state = next_state
            ep_reward += float(reward)

            if len(replay) >= args.batch_size:
                states, actions, rewards, next_states, dones = replay.sample(args.batch_size)
                states = torch.tensor(states, dtype=torch.float32).to(device)
                actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1).to(device)
                rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1).to(device)
                next_states = torch.tensor(next_states, dtype=torch.float32).to(device)
                dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1).to(device)

                q_values = policy_net(states).gather(1, actions)
                with torch.no_grad():
                    next_q = target_net(next_states).max(1)[0].unsqueeze(1)
                    target = rewards + (1 - dones) * args.gamma * next_q
                loss = torch.nn.functional.mse_loss(q_values, target)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=5.0)
                optimizer.step()

            if eps > args.eps_final:
                eps = max(args.eps_final, eps - eps_decay)

            if total_steps % args.target_update == 0:
                target_net.load_state_dict(policy_net.state_dict())

            if done:
                break

        episode_rewards.append(ep_reward)
        if (ep + 1) % args.log_interval == 0:
            avg = np.mean(episode_rewards[-args.log_interval:])
            print(f"Ep {ep+1}/{args.episodes} avg_reward(last {args.log_interval})={avg:.2f} eps={eps:.3f}")

    os.makedirs(args.save_dir, exist_ok=True)
    torch.save(policy_net.state_dict(), os.path.join(args.save_dir, "policy_net.pth"))
    torch.save(optimizer.state_dict(), os.path.join(args.save_dir, "optimizer.pth"))
    meta = {
        "state_dim": state_dim,
        "n_actions": n_actions,
        "hidden": args.hidden,
        "ticker": args.ticker,
        "period": args.period
    }
    with open(os.path.join(args.save_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    pd.Series(episode_rewards).to_csv(os.path.join(args.save_dir, "episode_rewards.csv"), index=False)
    print("Training finished. Model and logs saved to", args.save_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", type=str, default="AAPL") # 股票代碼
    parser.add_argument("--period", type=str, default="2y") # 資料期間
    parser.add_argument("--train_frac", type=float, default=0.8) # 訓練資料比例
    parser.add_argument("--initial_cash", type=float, default=20000) # 初始資金
    parser.add_argument("--max_shares", type=int, default=10) # 最大持股數
    parser.add_argument("--episodes", type=int, default=500) # 訓練回合數
    parser.add_argument("--batch_size", type=int, default=32) # 批次大小
    parser.add_argument("--replay_size", type=int, default=5000) # 回放緩衝區大小
    parser.add_argument("--lr", type=float, default=1e-3) # 學習率
    parser.add_argument("--gamma", type=float, default=0.99) # 折扣因子
    parser.add_argument("--eps_start", type=float, default=1.0) # epsilon 起始值
    parser.add_argument("--eps_final", type=float, default=0.05) # epsilon 最小值
    parser.add_argument("--eps_decay_steps", type=int, default=5000) # epsilon 衰減步數
    parser.add_argument("--target_update", type=int, default=500) # 目標網路更新頻率
    parser.add_argument("--hidden", type=int, default=128) # 隱藏層大小
    parser.add_argument("--seed", type=int, default=42) # 隨機種子
    parser.add_argument("--save_dir", type=str, default="models") # 模型保存目錄
    parser.add_argument("--log_interval", type=int, default=10) # 日誌輸出間隔
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto", help="Device to run on") # 運行設備
    parser.add_argument("--interactive", action="store_true", help="Prompt for ticker and period interactively") # 互動式輸入
    args = parser.parse_args()

    if args.interactive and sys.stdin.isatty():
        ticker_in = input(f"Ticker (e.g. AAPL) [{args.ticker}]: ").strip() or args.ticker
        period_in = input(f"Period (years or period string, e.g. 2 or '6mo' or '2y') [{args.period}]: ").strip() or args.period
        args.ticker = ticker_in.upper()
        args.period = to_period(period_in)

    train(args)
