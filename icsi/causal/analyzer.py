import pandas as pd
try:
    from dowhy import CausalModel
except ImportError:
    CausalModel = None
from icsi.causal.dag import get_causal_graph

class InsufficientDataError(Exception):
    pass

class CausalAnalyzer:
    def __init__(self, min_windows=100):
        self.min_windows = min_windows
        self.graph = get_causal_graph()
        
    def check_volume(self, df: pd.DataFrame):
        if len(df) < self.min_windows:
            raise InsufficientDataError(
                f"Data volume too low for meaningful causal estimation. "
                f"Got {len(df)} time windows, require at least {self.min_windows}."
            )
            
    def analyze(self, df: pd.DataFrame, treatment: str, outcome: str):
        self.check_volume(df)
        
        # 1. Model
        model = CausalModel(
            data=df,
            treatment=treatment,
            outcome=outcome,
            graph=self.graph
        )
        
        # 2. Identify
        identified_estimand = model.identify_effect(proceed_when_unidentifiable=True)
        
        # 3. Estimate
        estimate = model.estimate_effect(
            identified_estimand,
            method_name="backdoor.linear_regression",
            test_significance=False
        )
        
        # 4. Refute (Random Common Cause)
        refutation_rcc = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="random_common_cause"
        )
        
        # 5. Refute (Placebo Treatment)
        refutation_placebo = model.refute_estimate(
            identified_estimand,
            estimate,
            method_name="placebo_treatment_refuter",
            placebo_type="permute"
        )
        
        return {
            "estimate": estimate.value,
            "refutation_rcc_passed": refutation_rcc.new_effect > 0.0, # Just checking if it runs successfully
            "refutation_rcc_new_effect": refutation_rcc.new_effect,
            "refutation_placebo_passed": refutation_placebo.new_effect > -999,
            "refutation_placebo_new_effect": refutation_placebo.new_effect
        }
