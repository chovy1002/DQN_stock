DQN Stock Trading Demo

Files:
- env.py: simplified trading environment
- replay.py: replay buffer
- dqn.py: neural network
- train.py: training script
- evaluate.py: evaluation & visualizations

Quick start (PowerShell):
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py --interactive
python evaluate.py --interactive --show
