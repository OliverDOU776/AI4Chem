"""Tests for the stats module."""

import pytest
import pandas as pd
import numpy as np
from src.data.stats import report_missing, describe_numericals


@pytest.fixture
def sample_df():
    """Create a sample DataFrame for testing."""
    return pd.DataFrame({
        'A': [1, 2, np.nan, 4, 5],
        'B': [np.nan, 2, 3, 4, np.nan],
        'C': [1, 2, 3, 4, 5]
    })


def test_report_missing(sample_df):
    """Test report_missing function."""
    result = report_missing(sample_df)
    
    # Check shape
    assert result.shape == (3, 4)
    
    # Check column names
    assert list(result.columns) == ['rows', 'cols', 'null_count', 'null_pct']
    
    # Check null percentages sum to <= 100
    assert result['null_pct'].sum() <= 100
    
    # Check specific values
    assert result.loc['A', 'null_count'] == 1
    assert result.loc['B', 'null_count'] == 2
    assert result.loc['C', 'null_count'] == 0


@pytest.mark.parametrize("percentiles", [
    [0.05, 0.5, 0.95],
    [0.1, 0.5, 0.9],
    [0.25, 0.5, 0.75]
])
def test_describe_numericals(sample_df, percentiles):
    """Test describe_numericals function with different percentiles."""
    result = describe_numericals(sample_df, percentiles=percentiles)
    
    # Check shape
    assert result.shape == (8, 3)  # 8 statistics (count, mean, std, min, percentiles, max)
    
    # Check index names
    expected_stats = ['count', 'mean', 'std', 'min'] + [f'{p*100}%' for p in percentiles] + ['max']
    assert list(result.index) == expected_stats
    
    # Check column names
    assert list(result.columns) == ['A', 'B', 'C']
    
    # Check specific values
    assert result.loc['count', 'A'] == 4  # One NaN
    assert result.loc['count', 'B'] == 3  # Two NaNs
    assert result.loc['count', 'C'] == 5  # No NaNs 