import math
import pandas as pd
from typing import Dict, List, Tuple

def compute_metrics_for_predictions(predictions: List[Tuple[str, str]]) -> Dict:
    """
    predictions: list of (true_label, pred_label) where labels are 'sensitive' or 'non_sensitive'
    """
    tp = tn = fp = fn = 0
    for true, pred in predictions:
        true = true.lower()
        pred = pred.lower()
        if true == 'sensitive' and pred == 'sensitive':
            tp += 1
        elif true == 'non_sensitive' and pred == 'non_sensitive':
            tn += 1
        elif true == 'non_sensitive' and pred == 'sensitive':
            fp += 1
        elif true == 'sensitive' and pred == 'non_sensitive':
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
    recall = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float('nan')
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float('nan')

    return {
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'precision': precision, 'recall': recall, 'f1': f1, 'fpr': fpr
    }