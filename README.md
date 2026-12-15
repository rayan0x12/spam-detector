# SMS Spam Detector (Naive Bayes)

A small, end-to-end spam classifier for SMS messages. It uses a **bag-of-words** representation (unigrams + bigrams) and a **Multinomial Naive Bayes** classifier, packaged as a single scikit-learn `Pipeline` and saved with `joblib`.

> Built as part of the HTB Academy AI course (Spam Detection module). Arabic version: [README_AR.md](README_AR.md)

## Quick start

```bash
git clone <your-repo-url>
cd spam-detector
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/predict.py "FREE entry! Text WIN to 80085 now!"
```

Example output (from the included model):

| Message | Prediction | Spam probability |
|---|---|---|
| Congratulations! You've won a $1000 Walmart gift card... | Spam | 1.00 |
| Hey, are we still meeting up for lunch today? | Not-Spam | 0.00 |
| Urgent! Your account has been compromised... | Spam | 0.96 |
| Reminder: Your appointment is scheduled for tomorrow at 10am. | Not-Spam | 0.00 |
| FREE entry in a weekly competition to win an iPad... | Spam | 1.00 |

## Project structure

```
spam-detector/
├── model/
│   └── spam_detection_model.joblib   # trained Pipeline (CountVectorizer + MultinomialNB)
├── src/
│   ├── preprocessing.py              # text cleaning (must match training exactly)
│   ├── train.py                      # download data, tune, evaluate, save model
│   ├── predict.py                    # classify new messages
│   └── upload_model.py               # upload the model to the HTB evaluation portal
├── tests/
│   └── test_model.py
├── requirements.txt
└── README.md
```

## The idea behind the model

### 1. Bayes' theorem

We want the probability that a message is spam *given the words it contains*:

```
P(Spam | words) = P(words | Spam) * P(Spam) / P(words)
```

| Term | Name | Meaning |
|---|---|---|
| `P(Spam \| words)` | Posterior | what we want: is it spam, given its content |
| `P(words \| Spam)` | Likelihood | how typical are these words in spam messages |
| `P(Spam)` | Prior | share of all messages that are spam |
| `P(words)` | Marginal likelihood | how common these words are overall |

We compute this for both classes (spam and ham) and pick the class with the higher posterior. The denominator is the same for both classes, so for the decision it can be ignored.

### 2. The "naive" assumption

Computing `P(words | Spam)` exactly is impractical because words depend on each other. Naive Bayes assumes words are **independent given the class**, which turns the likelihood into a simple product:

```
P(words | Spam) = P(word1 | Spam) * P(word2 | Spam) * ... * P(wordN | Spam)
```

The assumption is not true in real language, but the classifier works very well for text anyway. A side effect is that predicted probabilities tend to be extreme (close to 0 or 1), so treat them as a confidence signal, not as calibrated certainty.

### 3. Smoothing (`alpha`)

If a word never appeared in spam during training, its probability would be 0 and would wipe out the whole product. Laplace/Lidstone smoothing adds a small `alpha` to every count so no probability is ever exactly zero. The best value here (found by grid search) is `alpha = 0.25`.

## How the model was built

```
raw SMS ─► preprocessing ─► CountVectorizer (1-2 grams) ─► MultinomialNB ─► spam / ham
```

### Step 1: Data
[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (UCI): 5,574 messages labelled `ham` or `spam`, collected by Almeida, Gómez Hidalgo and Yamakami. Duplicates are dropped before training. The dataset is imbalanced (about 87% ham, 13% spam), which is why F1 is used instead of accuracy. It is real spam and may contain explicit language.

### Step 2: Preprocessing (`src/preprocessing.py`)
1. **Lowercase**: `Free` and `free` become the same token.
2. **Regex cleanup**: keep only `a-z`, whitespace, `$` and `!` (digits and other punctuation are removed; `$` and `!` are kept as spam hints).
3. **Tokenize** with NLTK's `word_tokenize`.
4. **Remove stop words** (`the`, `is`, `and`, ...).
5. **Stem** with `PorterStemmer` (`winning` → `win`).
6. **Join** tokens back into one string.

### Step 3: Features
`CountVectorizer(min_df=1, max_df=0.9, ngram_range=(1, 2))`
- unigrams + bigrams, so `free prize` is a feature on its own
- terms that appear in more than 90% of messages are dropped
- the fitted vocabulary of the included model has **37,069** terms

### Step 4: Model and tuning (`src/train.py`)
- `Pipeline([vectorizer, MultinomialNB])` so the same transformation is always applied before the classifier.
- `GridSearchCV` over `alpha ∈ {0.01, 0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0}` with 5-fold cross-validation and **F1** as the metric (8 values × 5 folds = 40 fits).
- Best result: `alpha = 0.25`.

### Step 5: Evaluation
`train.py` holds out 20% of the data (stratified) for testing and prints a confusion matrix and classification report, then refits the best configuration on all the data and saves it. The course material reports this confusion matrix for its test set: 889 true negatives, 5 false positives, 0 false negatives, 140 true positives. Run `train.py` yourself to get the numbers for your own split.

### Step 6: Saving
The whole pipeline is saved with `joblib.dump`. It stores the vocabulary and learned probabilities, but **not** the preprocessing code. That is why `predict.py` calls `preprocess_message` before `model.predict`.

## Usage

**Predict from Python**

```python
import sys; sys.path.insert(0, "src")
from predict import load_model, classify

model = load_model()
print(classify(model, ["Free entry! Text WIN to 80085 now!"]))
```

**Retrain**

```bash
python src/train.py                      # downloads the dataset from UCI
python src/train.py --data path/to/SMSSpamCollection
```

**Upload to the HTB evaluation portal**

Connect to the HTB VPN, spawn the VM, then:

```bash
python src/upload_model.py --host <VM-IP>
```

**Run the tests**

```bash
pytest
```

## Known limitations

- `CountVectorizer`'s default `token_pattern` ignores single characters and symbols, so `$` and `!` are kept by preprocessing but dropped at vectorization. To keep them, pass `token_pattern=r"[a-z]+|[$!]"` and retrain.
- Bag-of-words keeps only local word order (bigrams); it has no deeper understanding of meaning.
- Trained on English SMS from a specific period; phishing-style messages are under-represented, so confidence on them is lower.
- Preprocessing lives outside the pipeline. Wrapping it in a `FunctionTransformer` would let the saved model accept raw text directly.

## Security note

`joblib` files are Python pickles. **Only load model files you trust**, because loading an untrusted one can execute arbitrary code. The model must be loaded with a compatible scikit-learn version (this one was inspected with 1.9.1).

## Credits

Dataset: T. A. Almeida, J. M. Gómez Hidalgo, A. Yamakami, *Contributions to the Study of SMS Spam Filtering: New Collection and Results*, ACM DocEng 2011.
