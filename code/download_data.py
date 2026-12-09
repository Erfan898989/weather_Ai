"""
download_data.py — Download the dataset from cmd (no browser needed).

What this file does:
1. Downloads the dataset "DS Dataset"
   from Kaggle with kagglehub (a small Python package for Kaggle).
2. Copies the downloaded files into the DATA/ folder, right here in
   the WEATHER folder where cmd is running.

How to run it (from cmd, inside the WEATHER folder):
    python code/download_data.py

One-time setup first (only once, before the first run):
1. Make a free account on https://www.kaggle.com and sign in.
   (A free account is enough — the dataset is public.)
2. Click your profile picture -> Settings -> API.
   Under "API Tokens (Recommended)", click "Generate New Token".
   Kaggle shows the token once — copy it and save it somewhere safe.
   Never paste the token in a chat or share it with anyone.
   (Do NOT use "Create Legacy API Key" below it: that is the old way.)
3. Just run this script — it will ask you to paste the token:
       python code/download_data.py
   Paste the token (it starts with KGAT_) and press Enter.
   The script saves it in a file for kagglehub, so you only
   paste it once. You do NOT need to type any "set" or "echo"
   command yourself.
   NOTE: never type the < and > characters around the token.
   In cmd, < and > mean "read from / write to a file", so
   typing them breaks the command. Paste only the token itself.
4. Install kagglehub (it is already in requirements.txt):
       pip install kagglehub

NOTE: the download is about 243 MB. It contains a folder called
datasets/ with 7 subfolders, one per weather class:
Cloudy (312), Fog (300), Rainy (431), Sand (323), Shine (259),
Snow (204) and Sunrise (376). The photos are already sorted by
class — there is no labels file. We use only 5 of the 7 classes
(Cloudy, Fog, Rainy, Shine, Snow = 1,506 photos) and ignore
Sand and Sunrise (see prepare_data.py).
"""

import shutil
import sys
from pathlib import Path

# The WEATHER folder: this script lives in WEATHER/code/, so the
# project folder is the parent of the code/ folder. All paths below
# are built from it, so the scripts work no matter where you put
# the WEATHER folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# The Kaggle name of the dataset: <owner>/<dataset>.
DATASET = "vijayvkb98/ds-dataset"

# Where the dataset goes (inside the WEATHER folder).
DATA_DIR = PROJECT_ROOT / "DATA"


def clean_token(raw):
    """Clean a pasted token: remove spaces and any < > or quotes.

    Beginners often paste the token with < > around it, because
    instructions show it that way. In cmd, < and > are special
    characters, so a token saved with them never works. Stripping
    them here means pasting "<KGAT_...>" still works.
    """
    return raw.strip().strip("<>").strip().strip("\"'").strip()


def check_kaggle_token():
    """Check that kagglehub can log in; if not, ask for the token.

    kagglehub logs in with the new API token in one of these ways:
    - the KAGGLE_API_TOKEN environment variable, or
    - a file called access_token in C:\\Users\\<your name>\\.kaggle\\,
    or the older ways: a kaggle.json file in the same folder, or the
    KAGGLE_USERNAME and KAGGLE_KEY environment variables.

    If none of those is set, this function asks the user to paste
    the token right here in the terminal and saves it to the
    access_token file, so no "set" or "echo" cmd command is needed.
    Returns True when a token is ready, False when the user quits.
    """
    import os

    kaggle_dir = Path.home() / ".kaggle"
    env_token = clean_token(os.environ.get("KAGGLE_API_TOKEN", ""))
    if env_token:
        # Use the cleaned value for this run, in case it was set
        # with < > around it.
        os.environ["KAGGLE_API_TOKEN"] = env_token
        return True
    token_file = kaggle_dir / "access_token"
    if token_file.is_file() and clean_token(token_file.read_text(encoding="utf-8")):
        return True
    if (kaggle_dir / "kaggle.json").is_file():
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True

    # No token found anywhere: ask for it instead of failing.
    # This is the normal path the first time the script runs.
    print("Kaggle API token not found yet — one-time setup.")
    print()
    print("  1. On https://www.kaggle.com, go to your profile picture")
    print('     -> Settings -> API -> "Generate New Token".')
    print("  2. Copy the token (Kaggle shows it only once).")
    print("     Never paste the token in a chat — paste it here only.")
    print()
    for _attempt in range(3):
        raw = input("Paste your Kaggle token here and press Enter: ")
        token = clean_token(raw)
        if not token:
            print("No token entered. Stopping — run the script again when ready.")
            return False
        if not token.startswith("KGAT_"):
            print("That does not look like a Kaggle token — a real one")
            print("starts with KGAT_. Please copy it again from Kaggle.")
            continue
        # Save it so the next run (and kagglehub) finds it at once.
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        token_file.write_text(token, encoding="utf-8")
        os.environ["KAGGLE_API_TOKEN"] = token
        print(f"Token saved to {token_file} — you will not need to paste it again.")
        return True
    print("Still no valid token. Generate a new one on Kaggle and try again.")
    return False


def main():
    print("Downloading the dataset from Kaggle...")
    print(f"Dataset: {DATASET}")
    print(f"Target folder: {DATA_DIR}")
    print()

    if not check_kaggle_token():
        sys.exit(1)

    try:
        import kagglehub
    except ImportError:
        print("ERROR: kagglehub is not installed.")
        print("Install it with this command, then run this script again:")
        print("    pip install kagglehub")
        sys.exit(1)

    # Download the dataset. kagglehub saves it in its own cache folder
    # (for example C:\\Users\\<name>\\.cache\\kagglehub\\...), NOT here,
    # so the next step copies the files into DATA/ in the WEATHER folder.
    print("Downloading with kagglehub (about 243 MB, please wait)...")
    try:
        downloaded_path = Path(kagglehub.dataset_download(DATASET))
    except Exception as error:  # noqa: BLE001 - show any download error simply
        print()
        print(f"ERROR: the download failed: {error}")
        print("Check your internet connection and that you accepted")
        print("the dataset rules on its Kaggle page.")
        sys.exit(1)
    print(f"Downloaded to the kagglehub cache: {downloaded_path}")

    # Copy everything from the cache folder into DATA/.
    print(f"Copying files into {DATA_DIR} ...")
    DATA_DIR.mkdir(exist_ok=True)
    shutil.copytree(downloaded_path, DATA_DIR, dirs_exist_ok=True)

    print()
    print("Download finished. Checking what we got...")
    # The photos live in DATA/datasets/ (or in a nested copy of it,
    # if the download had an extra folder level inside).
    datasets_folder = None
    for candidate in (DATA_DIR / "datasets",):
        if candidate.is_dir():
            datasets_folder = candidate
            break
    if datasets_folder is None:
        found = [p for p in DATA_DIR.rglob("datasets") if p.is_dir()]
        if found:
            datasets_folder = found[0]
    if datasets_folder is None:
        print("  WARNING: the datasets/ folder was not found in DATA/.")
    else:
        print(f"  Class folders: {datasets_folder}")
        for name in ("Cloudy", "Fog", "Rainy", "Shine", "Snow"):
            folder = datasets_folder / name
            if folder.is_dir():
                photos = [p for p in folder.rglob("*")
                          if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
                print(f"    {name}: {len(photos)} photos")
            else:
                print(f"    {name}: folder not found")

    print()
    print("Done! Next step:")
    print("    python code/prepare_data.py")


if __name__ == "__main__":
    main()
