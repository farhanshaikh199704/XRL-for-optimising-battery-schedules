"""Explainability methods for German battery-dispatch RL experiments."""
from .common import (
    ObservationSchema, feature_names_from_state_vars, flattened_feature_names,
    validate_observation_matrix, load_step_recording, validate_classifier_datasets,
)
from .dataset_audit import audit_classifier_splits
from .q1_dqn import DQNActionExplainer
from .q1_ppo import PPOPolicyExplainer
from .q1_sac import SACPolicyExplainer
from .q2_pnl import TemporalPnLAnalyzer
from .recording import record_vec_episode
from .q3_forecast import PerfectForecastPolicyCounterfactual

__all__ = [
    "ObservationSchema", "feature_names_from_state_vars", "flattened_feature_names",
    "validate_observation_matrix", "load_step_recording", "validate_classifier_datasets",
    "audit_classifier_splits", "DQNActionExplainer", "PPOPolicyExplainer",
    "SACPolicyExplainer", "TemporalPnLAnalyzer", "record_vec_episode",
    "PerfectForecastPolicyCounterfactual",
]
