"""Causal access to precomputed daily TFT forecast profiles.

The augmented RL datasets store one 24-hour forecast profile per delivery day,
repeated on each hourly row of that day.  The profile for delivery day D is
assumed to be issued at 12:00 on D-1 (as documented by the TFT pipeline).

For a rolling horizon that reaches a delivery day whose profile has not yet
been issued, this module uses a transparent persistence fallback: the latest
available profile, indexed by hour-of-day, is carried forward.  The returned
metadata identifies which horizon positions are genuine TFT forecasts and
which are fallback values.  Realised pool prices are never read here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd


FORECAST_GROUPS = ("p10", "p50", "p90", "uncertainty")
FORECAST_COLUMNS = {
    group: tuple(f"TFT_{group}_h{hour:02d}" for hour in range(24))
    for group in FORECAST_GROUPS
}


@dataclass(frozen=True)
class ForecastHorizon:
    """Forecast values and provenance for a requested sequence of hours."""

    values: Dict[str, np.ndarray]
    is_tft: np.ndarray
    source_delivery_dates: tuple[str, ...]
    target_timestamps: tuple[pd.Timestamp, ...]

    @property
    def fallback_mask(self) -> np.ndarray:
        return ~self.is_tft


class CausalTFTForecastProvider:
    """Serve causal hourly forecasts from daily profiles in an augmented CSV.

    Args:
        data: DataFrame containing ``timestamp`` and all 96 TFT columns.
        issue_hour: Local hour at which the following delivery day's forecast
            becomes available. The project pipeline documents noon (12).
        fallback: Currently supports ``"latest_profile_same_hour"``. For a
            target hour whose daily profile is not yet available, use the
            same hour-of-day from the most recent profile already available.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        *,
        issue_hour: int = 12,
        fallback: str = "latest_profile_same_hour",
    ) -> None:
        if not 0 <= issue_hour <= 23:
            raise ValueError("issue_hour must be between 0 and 23")
        if fallback != "latest_profile_same_hour":
            raise ValueError(f"Unsupported fallback policy: {fallback!r}")
        required = {"timestamp", *[c for cols in FORECAST_COLUMNS.values() for c in cols]}
        missing = sorted(required.difference(data.columns))
        if missing:
            raise ValueError(f"Forecast data is missing columns: {missing}")

        frame = data.loc[:, ["timestamp", *[c for cols in FORECAST_COLUMNS.values() for c in cols]]].copy()
        # The project splits use two timestamp string formats (ISO in H1 2025,
        # day-first in the other splits), so request mixed-format parsing.
        try:
            frame["timestamp"] = pd.to_datetime(
                frame["timestamp"], format="mixed", dayfirst=True, errors="coerce"
            )
        except TypeError:  # compatibility with older pandas releases
            frame["timestamp"] = pd.to_datetime(
                frame["timestamp"], dayfirst=True, errors="coerce"
            )
        if frame["timestamp"].isna().any():
            bad = int(frame["timestamp"].isna().sum())
            raise ValueError(f"{bad} timestamp values could not be parsed")
        if frame["timestamp"].duplicated().any():
            raise ValueError("timestamp must be unique")
        frame = frame.sort_values("timestamp")
        frame["delivery_date"] = frame["timestamp"].dt.normalize()

        self.issue_hour = issue_hour
        self.fallback = fallback
        self._profiles: Dict[pd.Timestamp, Dict[str, np.ndarray]] = {}
        for day, daily in frame.groupby("delivery_date", sort=True):
            profile: Dict[str, np.ndarray] = {}
            for group, cols in FORECAST_COLUMNS.items():
                values = daily.loc[:, list(cols)].to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"Non-finite {group} forecast values on {day.date()}")
                # The profile is expected to be repeated on every hourly row.
                if not np.allclose(values, values[0], rtol=0.0, atol=1e-8):
                    raise ValueError(
                        f"{group} TFT profile changes within delivery day {day.date()}"
                    )
                profile[group] = values[0].copy()
            self._profiles[pd.Timestamp(day)] = profile
        if not self._profiles:
            raise ValueError("No daily forecast profiles found")
        self._days = tuple(sorted(self._profiles))

    @classmethod
    def from_csv(cls, path: str, **kwargs) -> "CausalTFTForecastProvider":
        data = pd.read_csv(path)
        return cls(data, **kwargs)

    def _latest_available_day(self, decision_time: pd.Timestamp) -> pd.Timestamp:
        available = [
            day for day in self._days
            if decision_time >= day - pd.Timedelta(days=1) + pd.Timedelta(hours=self.issue_hour)
        ]
        if not available:
            raise ValueError(
                f"No TFT forecast profile had been issued by {decision_time}; "
                "cannot construct a causal fallback."
            )
        return available[-1]

    def get_horizon(
        self,
        decision_time,
        horizon: int = 24,
        *,
        groups: Sequence[str] = FORECAST_GROUPS,
    ) -> ForecastHorizon:
        """Return the next ``horizon`` hourly forecast values at decision time.

        A target day's own profile is used only if its issue time has passed.
        Otherwise, the latest already-issued profile is carried forward by
        hour-of-day. ``is_tft`` is True only for positions using the target
        delivery day's own issued profile.
        """
        decision = pd.Timestamp(decision_time)
        if decision.tzinfo is not None:
            raise ValueError("Use timezone-naive timestamps in the dataset's local time zone")
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        unknown = sorted(set(groups).difference(FORECAST_GROUPS))
        if unknown:
            raise ValueError(f"Unknown forecast groups: {unknown}")

        targets = tuple(decision + pd.Timedelta(hours=i) for i in range(horizon))
        values = {group: np.empty(horizon, dtype=float) for group in groups}
        is_tft = np.zeros(horizon, dtype=bool)
        sources = []

        for i, target in enumerate(targets):
            target_day = target.normalize()
            issue_time = target_day - pd.Timedelta(days=1) + pd.Timedelta(hours=self.issue_hour)
            if target_day in self._profiles and decision >= issue_time:
                source_day = target_day
                is_tft[i] = True
            else:
                source_day = self._latest_available_day(decision)
            source_profile = self._profiles[source_day]
            hour = target.hour
            for group in groups:
                values[group][i] = source_profile[group][hour]
            sources.append(source_day.strftime("%Y-%m-%d"))

        return ForecastHorizon(
            values=values,
            is_tft=is_tft,
            source_delivery_dates=tuple(sources),
            target_timestamps=targets,
        )

    def get_observation_vector(self, decision_time) -> np.ndarray:
        """Return the 96-value vector for the current delivery day.

        This mirrors the RL dataset's feature ordering. It is intended for
        inspection/parity checks; MPC should generally call ``get_horizon``.
        """
        decision = pd.Timestamp(decision_time)
        day = decision.normalize()
        issue_time = day - pd.Timedelta(days=1) + pd.Timedelta(hours=self.issue_hour)
        if day not in self._profiles or decision < issue_time:
            raise ValueError(f"Current-day TFT profile is not available at {decision}")
        return np.concatenate([self._profiles[day][g] for g in FORECAST_GROUPS]).astype(float)
