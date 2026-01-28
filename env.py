import numpy as np
import pandas as pd

class StockTradingEnv:
    def __init__(self, df, initial_cash=10000, max_shares=1):
        self.df = df.reset_index(drop=True).copy()
        self.initial_cash = initial_cash
        self.max_shares = max_shares
        self._prepare()
        self.reset()

    def _prepare(self):
        df = self.df
        df['sma5'] = df['Close'].rolling(5, min_periods=1).mean() # 5天平均價格
        df['sma10'] = df['Close'].rolling(10, min_periods=1).mean() # 10天平均價格
        df['price_norm'] = df['Close'] / df['Close'].iloc[0] # 正規化價格
        df['sma5_norm'] = df['sma5'] / df['Close'].iloc[0] # 正規化5天平均價格
        df['sma10_norm'] = df['sma10'] / df['Close'].iloc[0] # 正規化10天平均價格
        self.df = df

    def reset(self, start_index=0):
        self.t = start_index
        self.cash = float(self.initial_cash)
        self.shares = 0.0
        self.done = False
        self._update_portfolio()
        return self._get_obs()

    def _get_obs(self, idx=None):
        if idx is None:
            idx = self.t
        # 保險處理：若 idx 超出範圍，使用最後一列
        if idx < 0:
            idx = 0
        if idx >= len(self.df):
            idx = len(self.df) - 1

        # 用 iloc 確保回傳單一列（row 為 Series）
        row = self.df.iloc[idx]

        # 明確轉成純數值（float）再組成 numpy array
        price_norm = float(row['price_norm'])
        sma5_norm = float(row['sma5_norm'])
        sma10_norm = float(row['sma10_norm'])
        has_shares = 1.0 if float(self.shares) > 0.0 else 0.0
        cash_ratio = float(self.cash) / float(self.initial_cash)
        shares_ratio = float(self.shares) / max(1.0, float(self.max_shares))

        return np.array([
            price_norm,
            sma5_norm,
            sma10_norm,
            has_shares,
            cash_ratio,
            shares_ratio
        ], dtype=np.float32)

    def step(self, action):
        prev_value = self.portfolio_value
        price = float(self.df.loc[self.t, 'Close'])
        if action == 1:  # buy
            if self.cash >= price and self.shares < self.max_shares:
                self.shares += 1.0
                self.cash -= price
        elif action == 2:  # sell
            if self.shares >= 1.0:
                self.shares -= 1.0
                self.cash += price
        # move time
        self.t += 1
        if self.t >= len(self.df) - 1:
            self.done = True
        self._update_portfolio()
        reward = self.portfolio_value - prev_value
        obs = self._get_obs() if not self.done else np.zeros(self._get_obs().shape, dtype=np.float32)
        return obs, float(reward), bool(self.done), {}

    def _update_portfolio(self):
        price = float(self.df.loc[self.t, 'Close'])
        self.portfolio_value = self.cash + self.shares * price

    def render_actions(self, actions):
        df = self.df.copy()
        df = df.iloc[:len(actions)].copy()
        df['action'] = actions
        return df
