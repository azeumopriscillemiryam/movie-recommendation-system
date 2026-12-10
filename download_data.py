import requests
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

ZIP_PATH = DATA_DIR / "movielens.zip"

print("Downloading MovieLens dataset...")

response = requests.get(URL, timeout=120)
response.raise_for_status()

ZIP_PATH.write_bytes(response.content)

print("Extracting dataset...")

with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
    zip_ref.extractall(DATA_DIR)

ZIP_PATH.unlink()

print("Dataset downloaded successfully!")
print("Location: data/ml-latest-small")

for file in (DATA_DIR / "ml-latest-small").iterdir():
    print(file.name)