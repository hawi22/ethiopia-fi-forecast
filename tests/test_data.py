import pandas as pd
import os

def test_data_loading():
    """Check if the enriched data file exists and has records."""
    path = "data/processed/ethiopia_fi_enriched.csv"
    assert os.path.exists(path)
    df = pd.read_csv(path)
    assert len(df) > 0

def test_indicator_presence():
    """Ensure the core indicator exists in the dataset."""
    df = pd.read_csv("data/processed/ethiopia_fi_enriched.csv")
    assert 'ACC_OWNERSHIP' in df['indicator_code'].values