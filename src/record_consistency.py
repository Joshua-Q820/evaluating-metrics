import pandas as pd
from typing import Dict

def generate_record_consistency(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each (model_tag, record_id), compute consistency across the 10 runs.
    Uses only successful attempts (if multiple, uses the final successful one).
    """
    # First, get the successful predictions per (model, record, run)
    success_df = raw_df[raw_df['is_successful'] == True].copy()
    if success_df.empty:
        return pd.DataFrame()
    # For each model, record, run, keep the one with highest attempt_number
    idx = success_df.groupby(['model_tag', 'record_id', 'run_id'])['attempt_number'].idxmax()
    success_df = success_df.loc[idx]

    rows = []
    for (model_tag, record_id), group in success_df.groupby(['model_tag', 'record_id']):
        # Collect the 10 predictions (should be 10 if all succeeded)
        preds = group['parsed_prediction'].tolist()
        # Filter out None or invalid? We only have successful ones, so they are valid.
        # Count sensitive/non_sensitive
        n_sensitive = sum(1 for p in preds if p == 'sensitive')
        n_non_sensitive = len(preds) - n_sensitive
        n_valid = len(preds)
        # Agreement: proportion of predictions equal to the mode
        if n_valid > 0:
            mode_count = max(n_sensitive, n_non_sensitive)
            agreement = mode_count / n_valid
        else:
            agreement = float('nan')
        # Variance of a binary variable: p*(1-p) where p = proportion of sensitive
        if n_valid > 1:
            p = n_sensitive / n_valid
            var = p * (1 - p)
        else:
            var = float('nan')

        # Get category and type from any row
        first = group.iloc[0]
        rows.append({
            'model_tag': model_tag,
            'record_id': record_id,
            'category': first['category'],
            'type': first['type'],
            'ground_truth': first['normalized_ground_truth'],
            'n_valid_runs': n_valid,
            'n_sensitive_predictions': n_sensitive,
            'n_non_sensitive_predictions': n_non_sensitive,
            'agreement_rate': agreement,
            'binary_variance': var,
        })
    return pd.DataFrame(rows)