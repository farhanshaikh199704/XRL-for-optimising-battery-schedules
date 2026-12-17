import numpy as np
import pandas as pd
import pytest

from forecasters.causal_forecast_provider import (
    CausalTFTForecastProvider,
    FORECAST_COLUMNS,
)


def make_data(days=3):
    rows = []
    start = pd.Timestamp("2025-01-01")
    for d in range(days):
        day = start + pd.Timedelta(days=d)
        profile = {}
        for group_idx, (group, cols) in enumerate(FORECAST_COLUMNS.items()):
            profile[group] = np.array([1000 * d + 100 * group_idx + h for h in range(24)], dtype=float)
        for hour in range(24):
            row = {"timestamp": day + pd.Timedelta(hours=hour)}
            for group, cols in FORECAST_COLUMNS.items():
                row.update({col: profile[group][h] for h, col in enumerate(cols)})
            rows.append(row)
    return pd.DataFrame(rows)


def test_daily_profile_repeated_and_observation_vector_order():
    provider = CausalTFTForecastProvider(make_data())
    vector = provider.get_observation_vector("2025-01-02 00:00")
    assert vector.shape == (96,)
    assert vector[0] == 1000
    assert vector[24] == 1100
    assert vector[48] == 1200
    assert vector[72] == 1300


def test_before_noon_next_day_uses_latest_profile_persistence_fallback():
    provider = CausalTFTForecastProvider(make_data())
    result = provider.get_horizon("2025-01-01 10:00", horizon=24)
    assert result.values["p50"][0] == 110
    # 1 Jan 23:00 is current-day genuine forecast; 2 Jan 00:00 onward falls back.
    assert result.is_tft[0] is np.bool_(True)
    assert result.is_tft[13] is np.bool_(True)
    assert result.is_tft[14] is np.bool_(False)
    assert result.values["p50"][14] == 100
    assert result.source_delivery_dates[14] == "2025-01-01"


def test_after_noon_next_day_profile_is_available():
    provider = CausalTFTForecastProvider(make_data())
    result = provider.get_horizon("2025-01-01 14:00", horizon=24)
    # First 10 hours are 1 Jan, remaining hours are 2 Jan.
    assert result.is_tft[:10].all()
    assert result.is_tft[10:].all()
    assert result.values["p50"][10] == 1100
    assert result.source_delivery_dates[10] == "2025-01-02"


def test_rejects_nonconstant_daily_profile():
    data = make_data()
    data.loc[1, "TFT_p50_h00"] += 1
    with pytest.raises(ValueError, match="changes within delivery day"):
        CausalTFTForecastProvider(data)


def test_rejects_missing_forecast_columns():
    data = make_data().drop(columns=["TFT_p90_h23"])
    with pytest.raises(ValueError, match="missing columns"):
        CausalTFTForecastProvider(data)
