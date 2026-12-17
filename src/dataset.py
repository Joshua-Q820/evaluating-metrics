import pandas as pd
import logging
from pathlib import Path
from datasets import load_dataset
from typing import Optional

logger = logging.getLogger(__name__)

def load_and_validate_dataset(config: dict) -> pd.DataFrame:
    dataset_name = config['dataset']['name']
    revision = config['dataset'].get('revision')
    local_csv_path = Path(config['dataset']['local_csv_path'])
    download_if_missing = config['dataset'].get('download_if_missing', True)
    force_download = config['dataset'].get('force_download', False)

    # Decide whether to download
    need_download = force_download or (not local_csv_path.exists())
    if need_download and download_if_missing:
        logger.info(f"Loading dataset {dataset_name} from Hugging Face...")
        ds = load_dataset(dataset_name, revision=revision, split='train')
        df = ds.to_pandas()
        local_csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(local_csv_path, index=False)
        logger.info(f"Saved dataset to {local_csv_path}")
    elif local_csv_path.exists():
        logger.info(f"Loading dataset from local CSV: {local_csv_path}")
        df = pd.read_csv(local_csv_path)
    else:
        raise FileNotFoundError(f"Dataset CSV not found at {local_csv_path} and download is disabled.")

    # ---- FIX: Strip trailing whitespace from Category column ----
    # This ensures the model's output (e.g. "PCI DSS") matches the dataset's
    # stored value (e.g. "PCI DSS ") during strict parsing.
    df['Category'] = df['Category'].str.strip()

    # ---- Validation ----
    logger.info("Dataset validation summary:")
    logger.info(f"  Number of rows: {len(df)}")
    logger.info(f"  Columns: {list(df.columns)}")
    logger.info(f"  Data types:\n{df.dtypes}")

    required = ['ID', 'Category', 'Type', 'Test data', 'Ground Truth (sensitive/non sensitive)']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    categories = df['Category'].unique()
    types = df['Type'].unique()
    gt_values = df['Ground Truth (sensitive/non sensitive)'].unique()
    logger.info(f"  Unique Category values: {list(categories)}")
    logger.info(f"  Unique Type values: {list(types)}")
    logger.info(f"  Unique Ground Truth values: {list(gt_values)}")

    missing_counts = df.isnull().sum()
    logger.info(f"  Missing value counts:\n{missing_counts}")

    if 'ID' in df.columns:
        dup_ids = df['ID'].duplicated().sum()
        logger.info(f"  Duplicate ID count: {dup_ids}")
    dup_text = df['Test data'].duplicated().sum()
    logger.info(f"  Duplicate text count: {dup_text}")

    # ---- Normalize ground truth ----
    allowed = {'sensitive', 'non_sensitive'}
    # Lower-case, then replace spaces with underscores
    df['normalized_ground_truth'] = (
        df['Ground Truth (sensitive/non sensitive)']
        .astype(str)
        .str.lower()
        .str.replace(' ', '_')
    )
    # Verify after normalization
    if not set(df['normalized_ground_truth']).issubset(allowed):
        raise ValueError(
            f"Ground truth values after normalization: "
            f"{set(df['normalized_ground_truth'])} not subset of {allowed}"
        )

    # Check missing
    if df['Test data'].isnull().any():
        raise ValueError("Some rows have missing 'Test data'.")
    if df['normalized_ground_truth'].isnull().any():
        raise ValueError("Some rows have missing ground truth.")

    logger.info("Dataset validation passed.")
    return df