from pathlib import Path
from dotenv import load_dotenv
import pandas as pd
import os

def load_data() -> pd.DataFrame:
    load_dotenv()
    if not os.getenv("DATA_DIR"):
        raise ValueError("DATA_DIR is not set in the environment variables")
    data_dir = Path(os.getenv("DATA_DIR"))
    if not data_dir.exists():
        raise ValueError(f"DATA_DIR {data_dir} does not exist")
    return pd.read_pickle(data_dir / "data.pkl")
