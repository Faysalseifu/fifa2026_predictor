import pandas as pd
from pathlib import Path

# Define base directories
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

def load_raw_results() -> pd.DataFrame:
    """Load raw international football results."""
    file_path = RAW_DATA_DIR / "results.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Raw results file not found at {file_path}")
    return pd.read_csv(file_path)

def load_raw_shootouts() -> pd.DataFrame:
    """Load raw shootouts data."""
    file_path = RAW_DATA_DIR / "shootouts.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Raw shootouts file not found at {file_path}")
    return pd.read_csv(file_path)

def load_raw_goalscorers() -> pd.DataFrame:
    """Load raw goalscorers data."""
    file_path = RAW_DATA_DIR / "goalscorers.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"Raw goalscorers file not found at {file_path}")
    return pd.read_csv(file_path)

def save_processed_data(df: pd.DataFrame, filename: str) -> None:
    """Save cleaned/processed dataframe to the processed data directory."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    file_path = PROCESSED_DATA_DIR / filename
    df.to_csv(file_path, index=False)
    print(f"Data successfully saved to {file_path}")

def load_processed_data(filename: str) -> pd.DataFrame:
    """Load a processed dataset."""
    file_path = PROCESSED_DATA_DIR / filename
    if not file_path.exists():
        raise FileNotFoundError(f"Processed file not found at {file_path}")
    return pd.read_csv(file_path)

if __name__ == "__main__":
    print("Testing data loader...")
    try:
        df_results = load_raw_results()
        print(f"Successfully loaded {len(df_results)} rows from results.csv")
    except Exception as e:
        print(f"Failed to load raw results: {e}")
