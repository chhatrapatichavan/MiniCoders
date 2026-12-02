# Next Word Prediction using NLP

A statistical next-word prediction app built with Python, NLTK, and Streamlit. It learns word continuation frequencies from Jane Austen's *Emma* in the NLTK Gutenberg corpus. It uses only bigram and trigram language models; it does not use deep learning or generative language models.

## Features

- Automatically checks for and downloads the NLTK Gutenberg corpus when needed.
- Preprocesses the `austen-emma.txt` corpus with lowercase normalization, regular expressions, and NLTK's `RegexpTokenizer`.
- Builds bigram and trigram counts from the corpus and caches the model for the app session.
- Ranks up to five next-word suggestions by observed frequency.
- Prefers a matching trigram context and falls back to a bigram context when no trigram candidates exist.
- Lets you select a suggestion to append it to your sentence and continue predicting.
- Displays corpus token, vocabulary, bigram, and trigram statistics calculated from the loaded text.

## Technology

- Python
- Streamlit
- NLTK Gutenberg corpus and `RegexpTokenizer`
- Python `re`, `collections.Counter`, and `collections.defaultdict`

## How It Works

1. Load Jane Austen's `austen-emma.txt` from the NLTK Gutenberg corpus.
2. Lowercase the text, normalize punctuation, and tokenize it into words.
3. Count each word that follows a single word (bigram) and each word that follows a two-word context (trigram).
4. Use the final two input words to look up trigram candidates. If there are none, look up candidates for the final word in the bigram model.
5. Rank candidates by corpus frequency and show the top five.

### Bigram Model

A bigram uses the previous one word as context. For example, the context `love` can suggest words that followed `love` in the corpus.

### Trigram Model

A trigram uses the previous two words as context. For example, `I love` can suggest words observed after that pair. If this exact context has no continuations, the model falls back to the bigram context `love`.

## Project Structure

```text
Mini project/
├── app.py
├── model.py
├── preprocessing.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Use Python 3.9 or newer. From the project directory, create and activate a virtual environment, then install the dependencies:

```powershell
python3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The first app launch downloads the NLTK Gutenberg corpus if it is not already installed. Internet access is needed for that initial download.

## Run

```powershell
streamlit run app.py
```

## Example Usage
<img width="1917" height="872" alt="Screenshot 2026-12-02 230754" src="https://github.com/user-attachments/assets/a96a8acb-af4a-4a18-a7af-d3929bf9dd30" />
<img width="1912" height="607" alt="Screenshot 2026-12-02 230812" src="https://github.com/user-attachments/assets/a81ac3d7-785e-4995-a25d-f7a44855b4fb" />


Enter `I love` and choose **Predict Next Words**. The app displays the most frequent words found after that context in *Emma*. Select a suggestion to append it to the sentence, then predict again.

## Future Scope

- Compare frequency-based bigram and trigram performance on additional literary corpora.
- Add optional smoothing or backoff strategies while retaining statistical n-gram models.
- Evaluate predictions with held-out text and report standard language-model metrics.
