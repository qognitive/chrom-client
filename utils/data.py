from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import os

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_data() -> pd.DataFrame:
    load_dotenv(PROJECT_ROOT / ".env")
    if not os.getenv("DATA_DIR"):
        raise ValueError("DATA_DIR is not set in the environment variables")
    data_dir = Path(os.getenv("DATA_DIR"))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    if not data_dir.exists():
        raise ValueError(f"DATA_DIR {data_dir} does not exist")
    return pd.read_pickle(data_dir / "data.pkl")
