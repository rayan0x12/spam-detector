"""Train the SMS spam detector (CountVectorizer + MultinomialNB).

Usage:
    python src/train.py                       # downloads the dataset from UCI
    python src/train.py --data path/to/SMSSpamCollection
    python src/train.py --output model/my_model.joblib
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import joblib
import pandas as pd
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).parent))
from preprocessing import preprocess_message  # noqa: E402

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "model" / "spam_detection_model.joblib"


def download_dataset(dest: Path = Path("data")) -> Path:
    """Download and extract the SMS Spam Collection, return path to the TSV."""
    target = dest / "SMSSpamCollection"
    if target.exists():
        return target
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extractall(dest)
    return target


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "message"])
    print(f"Loaded {len(df)} rows, duplicates: {df.duplicated().sum()}, "
          f"missing: {int(df.isnull().sum().sum())}")
    return df.drop_duplicates().reset_index(drop=True)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("vectorizer", CountVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))),
        ("classifier", MultinomialNB()),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, help="path to a local SMSSpamCollection TSV file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="where to save the model")
    parser.add_argument("--cv", type=int, default=5, help="cross-validation folds")
    args = parser.parse_args()

    data_path = args.data or download_dataset()
    df = load_data(data_path)

    print("Preprocessing messages...")
    df["clean"] = df["message"].apply(preprocess_message)
    y = (df["label"] == "spam").astype(int)

    # 1) Honest evaluation: tune on the train split, score on a held-out test split
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], y, test_size=0.2, random_state=42, stratify=y
    )
    param_grid = {"classifier__alpha": [0.01, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0]}
    grid = GridSearchCV(build_pipeline(), param_grid, cv=args.cv, scoring="f1")
    grid.fit(X_train, y_train)
    print("Best parameters:", grid.best_params_)

    y_pred = grid.best_estimator_.predict(X_test)
    print("\nConfusion matrix (rows = true, cols = predicted; order: ham, spam):")
    print(confusion_matrix(y_test, y_pred))
    print("\n" + classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    # 2) Final model: refit with the best alpha on ALL the data
    final_model = build_pipeline().set_params(**grid.best_params_)
    final_model.fit(df["clean"], y)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, args.output)
    print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()
