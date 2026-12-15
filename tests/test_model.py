import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
warnings.filterwarnings("ignore")

from predict import classify, load_model  # noqa: E402
from preprocessing import preprocess_message  # noqa: E402


def test_preprocess_keeps_dollar_and_exclamation():
    out = preprocess_message("WINNER!! You won $500")
    assert "$" in out and "!" in out
    assert "500" not in out


def test_preprocess_removes_stop_words_and_stems():
    assert preprocess_message("the winners are winning") == "winner win"


def test_obvious_spam_and_ham():
    model = load_model()
    spam, ham = classify(model, [
        "FREE entry in a weekly competition to win an iPad. Just text WIN to 80085 now!",
        "Hey, are we still meeting up for lunch today?",
    ])
    assert spam["label"] == "Spam"
    assert ham["label"] == "Not-Spam"
