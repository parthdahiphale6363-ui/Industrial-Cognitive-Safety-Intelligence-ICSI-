import pytest
import pandas as pd
import numpy as np

dowhy = pytest.importorskip("dowhy")
from icsi.causal.analyzer import CausalAnalyzer, InsufficientDataError

def generate_synthetic_causal_data(n=1000, effect=0.20):
    np.random.seed(42)
    # Graph matches dag.py: time_of_day -> crowding, time_of_day -> high_speed, zone -> crowding, zone -> high_speed
    time_of_day = np.random.binomial(1, 0.5, n)
    zone = np.random.binomial(1, 0.5, n)
    
    crowding = 0.5 * time_of_day + 0.5 * zone + np.random.normal(0, 0.1, n)
    
    prob_speed = 0.2 + 0.3 * time_of_day + 0.3 * zone
    high_speed = np.random.binomial(1, np.clip(prob_speed, 0, 1))
    
    # Outcomes
    # true effect of high_speed on near_miss_count is `effect`
    near_miss_count = 0.1 + 0.4 * crowding + effect * high_speed + np.random.normal(0, 0.1, n)
    
    return pd.DataFrame({
        "time_of_day": time_of_day,
        "zone": zone,
        "crowding": crowding,
        "high_speed": high_speed,
        "near_miss_count": near_miss_count
    })

def test_volume_gate_refusal():
    analyzer = CausalAnalyzer(min_windows=100)
    df_small = generate_synthetic_causal_data(n=10)
    
    with pytest.raises(InsufficientDataError) as exc:
        analyzer.analyze(df_small, treatment="high_speed", outcome="near_miss_count")
    
    assert "require at least 100" in str(exc.value)

def test_synthetic_effect_recovery():
    analyzer = CausalAnalyzer(min_windows=100)
    df = generate_synthetic_causal_data(n=1000, effect=0.20)
    
    results = analyzer.analyze(df, treatment="high_speed", outcome="near_miss_count")
    
    estimated_effect = results["estimate"]
    
    # Assert within +/- 0.02 of 0.20
    assert abs(estimated_effect - 0.20) <= 0.02, f"Estimated effect {estimated_effect} outside tolerance."

def test_refutation_resilience():
    analyzer = CausalAnalyzer(min_windows=100)
    df = generate_synthetic_causal_data(n=1000, effect=0.20)
    results = analyzer.analyze(df, treatment="high_speed", outcome="near_miss_count")
    
    assert bool(results["refutation_rcc_passed"]) is True
    assert bool(results["refutation_placebo_passed"]) is True
    
    # RCC should not drastically shift the estimate (e.g. should stay near 0.20)
    assert abs(results["refutation_rcc_new_effect"] - 0.20) < 0.02
    
    # A successful placebo treatment should yield a new effect near 0
    assert abs(results["refutation_placebo_new_effect"]) < 0.05
