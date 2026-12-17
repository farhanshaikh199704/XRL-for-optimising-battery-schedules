"""Q2: temporal reward, grid-cash-flow and degradation-cost analysis."""
from pathlib import Path
import numpy as np
import pandas as pd

class TemporalPnLAnalyzer:
    """Analyse realised reward and tracked battery economics without imputing absent data."""
    def __init__(self,recording):
        if recording.empty or "reward" not in recording:
            raise ValueError("A non-empty recording with a reward column is required.")
        self.frame=recording.copy()
        self.frame["reward"]=pd.to_numeric(self.frame.reward,errors="raise")

    def step_diagnostics(self):
        df=self.frame.copy()
        df["cumulative_reward"]=df.reward.cumsum()
        if {"grid_cash_flow","degradation_cost"}.issubset(df.columns):
            df["accounting_residual"]=df.reward-(df.grid_cash_flow-df.degradation_cost)
        return df

    def _time_groups(self):
        df=self.frame.copy()
        if "timestamp" in df:
            ts=pd.to_datetime(df.timestamp,errors="coerce")
            if ts.isna().all(): raise ValueError("No parseable timestamps.")
            df["date"]=ts.dt.date.astype(str); df["hour"]=ts.dt.hour
        elif "step" in df:
            step=pd.to_numeric(df.step)
            df["date"]=(step//24).astype(int).astype(str); df["hour"]=step%24
        else: raise ValueError("Recording needs timestamp or step.")
        return df

    def daily_summary(self):
        df=self._time_groups()
        agg={"total_reward":("reward","sum"),"mean_reward":("reward","mean"),"steps":("reward","size")}
        for c in ("grid_cash_flow","degradation_cost","energy_flow"):
            if c in df: agg[f"total_{c}"]=(c,"sum")
        return df.groupby("date",as_index=False).agg(**agg)

    def hourly_summary(self):
        df=self._time_groups()
        agg={"mean_reward":("reward","mean")}
        for c in ("grid_cash_flow","degradation_cost","energy_flow","pool_price","soc"):
            if c in df: agg[f"mean_{c}"]=(c,"mean")
        return df.groupby("hour",as_index=False).agg(**agg)

    def critical_steps(self,top_n=10):
        df=self.step_diagnostics()
        if "step" not in df: df["step"]=np.arange(len(df))
        return df.loc[df.reward.abs().nlargest(top_n).index].sort_values("step")

    def save(self,output_dir):
        out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
        self.step_diagnostics().to_csv(out/"q2_step_diagnostics.csv",index=False)
        self.daily_summary().to_csv(out/"q2_daily_summary.csv",index=False)
        self.hourly_summary().to_csv(out/"q2_hourly_summary.csv",index=False)
        self.critical_steps().to_csv(out/"q2_critical_steps.csv",index=False)
        summary={"steps":len(self.frame),"total_reward":float(self.frame.reward.sum()),
                 "mean_step_reward":float(self.frame.reward.mean()),
                 "negative_reward_steps":int((self.frame.reward<0).sum()),
                 "positive_reward_steps":int((self.frame.reward>0).sum()),
                 "financial_components":[c for c in ("grid_cash_flow","degradation_cost") if c in self.frame]}
        pd.Series(summary).to_json(out/"q2_summary.json",indent=2)
        return summary
