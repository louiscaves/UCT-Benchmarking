import pandas as pd
import urllib3
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    balanced_accuracy_score
)
import ast
urllib3.disable_warnings()

def binaryMetrics(ref_obs, associated_orbits):
    # Extract reference IDs and satellite numbers
    refPruned = ref_obs[['id', 'satNo']].copy()

    # --- Vectorized expansion of sourcedData ---
    obs_to_sat = []

    for _, row in associated_orbits.iterrows():
        satNo = row['satNo']
        for obs_id in row['sourcedData']:
            obs_to_sat.append({'id': obs_id, 'satNo': satNo})

    ObsSatCandidates = pd.DataFrame(obs_to_sat)

    # --- Merge with reference truth ---
    merged = pd.merge(refPruned, ObsSatCandidates, on='id', how='left', suffixes=('_true', '_pred'))

    # Determine match
    merged['match'] = merged['satNo_true'] == merged['satNo_pred']

    # Count classification outcomes
    total_obs = len(refPruned)
    total_correlated = merged['satNo_pred'].notna().sum()
    true_positives = merged['match'].sum()
    false_positives = total_correlated - true_positives
    false_negatives = total_obs - total_correlated
    true_negatives = 0  # this definitely won't cause problems later on [LMK]

    # Prepare binary class vectors for metrics
    y_true = merged['match'].astype(int)
    y_pred = merged['satNo_pred'].notna().astype(int)

    # --- Compute standard classification metrics ---
    metrics_dict = {
        'TotalObs': [total_obs],
        'TotalCorrelated': [total_correlated],
        'TruePositives': [int(true_positives)],
        'FalsePositives': [int(false_positives)],
        'TrueNegatives': [true_negatives],
        'FalseNegatives': [int(false_negatives)],
        'Accuracy': [accuracy_score(y_true, y_pred)],
        'BalancedAccuracy': [balanced_accuracy_score(y_true, y_pred)],
        'CohenKappa': [cohen_kappa_score(y_true, y_pred)],
        'MatthewsCorrCoef': [matthews_corrcoef(y_true, y_pred)]
    }

    return pd.DataFrame(metrics_dict)
