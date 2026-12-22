from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

DATA_DIR = Path("data")
ZIP_PATH = DATA_DIR / "spam.zip"
DATA_FILE = DATA_DIR / "SMSSpamCollection"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

def load_and_clean_data():
    DATA_DIR.mkdir(exist_ok=True)

    if not DATA_FILE.exists():
        print("Downloading SMS Spam Collection dataset...")
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
        with zipfile.ZipFile(ZIP_PATH, "r") as archive:
            archive.extractall(DATA_DIR)

    df = pd.read_csv(
        DATA_FILE,
        sep="\\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8"
    )

    df = df.dropna(subset=["label", "message"])
    df = df.drop_duplicates()
    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin(["ham", "spam"])]

    return df
