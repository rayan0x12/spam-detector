"""Classify SMS messages with the trained model.

Usage:
    python src/predict.py "Free entry! Text WIN to 80085 now!"
    python src/predict.py            # runs on a few built-in examples
"""
import sys
import warnings
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).parent))
from preprocessing import preprocess_message  # noqa: E402

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "spam_detection_model.joblib"

EXAMPLES = [
    "Congratulations! You've won a $1000 Walmart gift card. Go to http://bit.ly/1234 to claim now.",
    "Hey, are we still meeting up for lunch today?",
    "Urgent! Your account has been compromised. Verify your details here: www.fakebank.com/verify",
    "Reminder: Your appointment is scheduled for tomorrow at 10am.",
    "FREE entry in a weekly competition to win an iPad. Just text WIN to 80085 now!",
]


def load_model(path: Path = MODEL_PATH):
    return joblib.load(path)


def classify(model, messages):
    processed = [preprocess_message(m) for m in messages]
    labels = model.predict(processed)
    probas = model.predict_proba(processed)
    return [
        {
            "message": msg,
            "label": "Spam" if lab == 1 else "Not-Spam",
            "spam_probability": float(p[1]),
            "not_spam_probability": float(p[0]),
        }
        for msg, lab, p in zip(messages, labels, probas)
    ]


def main() -> None:
    warnings.filterwarnings("ignore")
    messages = sys.argv[1:] or EXAMPLES
    model = load_model()
    for r in classify(model, messages):
        print(f"Message: {r['message']}")
        print(f"Prediction: {r['label']}")
        print(f"Spam Probability: {r['spam_probability']:.2f}")
        print(f"Not-Spam Probability: {r['not_spam_probability']:.2f}")
        print("-" * 50)


if __name__ == "__main__":
    main()
