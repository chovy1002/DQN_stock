import subprocess
import sys
import shlex

def to_period(user_input):
    # 如果使用者輸入純數字（年），轉成 'Ny'
    s = user_input.strip()
    if s == "":
        return "2y"
    if s.isdigit():
        return f"{s}y"
    # 若使用者輸入像 2.5 或小數，轉為整數年（向下）
    try:
        f = float(s)
        if f.is_integer():
            return f"{int(f)}y"
    except Exception:
        pass
    # 否則當作完整 period 字串回傳（例如 '6mo', '1y'）
    return s

def run_command(cmd_list):
    print("Running:", " ".join(shlex.quote(c) for c in cmd_list))
    # 使用相同的 python 執行器（venv 環境）
    p = subprocess.run([sys.executable] + cmd_list, shell=False)
    return p.returncode

def main():
    print("Interactive runner for this project")
    mode = input("Choose mode ('train' or 'eval') [train]: ").strip().lower() or "train"
    ticker = input("Ticker (e.g. AAPL) [AAPL]: ").strip().upper() or "AAPL"
    years = input("Period (years or period string, e.g. 2 or '6mo' or '2y') [2]: ").strip() or "2"
    period = to_period(years)

    if mode.startswith("t"):
        episodes = input("Episodes [20]: ").strip() or "20"
        batch_size = input("Batch size [32]: ").strip() or "32"
        replay_size = input("Replay size [2000]: ").strip() or "2000"
        lr = input("Learning rate [0.001]: ").strip() or "1e-3"
        save_dir = input("Save dir [models]: ").strip() or "models"
        cmd = [
            "train.py",
            "--ticker", ticker,
            "--period", period,
            "--episodes", episodes,
            "--batch_size", batch_size,
            "--replay_size", replay_size,
            "--lr", lr,
            "--save_dir", save_dir
        ]
        run_command(cmd)
    else:
        model_path = input("Model path [models/policy_net.pth]: ").strip() or "models/policy_net.pth"
        output_dir = input("Output dir [outputs]: ").strip() or "outputs"
        train_frac = input("Train fraction (0-1) [0.8]: ").strip() or "0.8"
        cmd = [
            "evaluate.py",
            "--ticker", ticker,
            "--period", period,
            "--model_path", model_path,
            "--output_dir", output_dir,
            "--train_frac", train_frac
        ]
        run_command(cmd)

if __name__ == "__main__":
    main()