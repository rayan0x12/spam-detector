"""Text preprocessing for the SMS spam detector.

IMPORTANT: this must stay identical to what was used at training time.
The saved model only contains the CountVectorizer + MultinomialNB, so any
raw message has to go through `preprocess_message` before prediction.
"""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

_NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
}


def ensure_nltk_data() -> None:
    """Download the NLTK data files only if they are missing."""
    for name, path in _NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


ensure_nltk_data()

STOP_WORDS = set(stopwords.words("english"))
STEMMER = PorterStemmer()


def preprocess_message(message: str) -> str:
    """Clean one raw SMS and return a space-separated string of stems."""
    message = message.lower()
    # keep only a-z, whitespace, "$" and "!" (strong spam signals)
    message = re.sub(r"[^a-z\s$!]", "", message)
    tokens = word_tokenize(message)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    tokens = [STEMMER.stem(t) for t in tokens]
    return " ".join(tokens)
