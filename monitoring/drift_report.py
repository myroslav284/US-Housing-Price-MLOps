"""
Data & Target Drift Monitoring Report using Evidently AI.

Compares the Training baseline distribution (2012-2019) against
the post-pandemic Holdout period (2022-2023) and exports an interactive HTML report.
"""

import logging
from pathlib import Path
import pandas as pd
import pandas.core.dtypes.common as _pd_common

# Compatibility shim for Evidently on Pandas 3.x
if not hasattr(_pd_common, "infer_dtype_from_object"):
    _pd_common.infer_dtype_from_object = lambda dtype: getattr(dtype, "type", dtype)

from evidently import Report
from evidently.presets import DataDriftPreset

from src.config import BASE_DIR, PROCESSED_DATA_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

REPORTS_DIR = BASE_DIR / "monitoring" / "reports"


def generate_drift_report(
    sample_size: int = 20_000,
    processed_dir: Path | str = PROCESSED_DATA_DIR,
    output_path: Path | str = REPORTS_DIR / "housing_drift_report.html",
) -> Path:
    """Generate and save an Evidently HTML Data Drift report (Train vs Holdout)."""
    processed_dir = Path(processed_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Loading Train (reference) and Holdout (current) feature datasets...")
    train_df = pd.read_parquet(processed_dir / "train_features.parquet")
    holdout_df = pd.read_parquet(processed_dir / "holdout_features.parquet")

    # Sample for fast statistical testing & lightweight HTML rendering
    ref_sample = train_df.sample(n=min(sample_size, len(train_df)), random_state=42)
    cur_sample = holdout_df.sample(n=min(sample_size, len(holdout_df)), random_state=42)

    logger.info(
        f"Running Evidently DataDriftPreset on {len(ref_sample):,} reference rows "
        f"vs {len(cur_sample):,} current rows..."
    )
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_sample, current_data=cur_sample)

    snapshot.save_html(str(output_path))
    logger.info(f"Drift report saved successfully to: {output_path}")
    return output_path


if __name__ == "__main__":
    generate_drift_report()