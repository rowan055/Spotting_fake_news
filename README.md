# Spotting Fake News

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)

Binary text classification on 44,898 news articles: which combination of text
representation and classifier actually separates fake news from real news, and what
happens when the best model meets articles from a different source.

## Results

Nine combinations of three text representations (CountVectorizer, TF-IDF, averaged
Word2Vec) and three classifiers (Multinomial Naive Bayes, LinearSVC, Random Forest),
all trained on the same 80/20 split of 44,898 articles.

| Model | Accuracy | F1 score |
| --- | --- | --- |
| **LinearSVC + TF-IDF** | **0.9938** | **0.9935** |
| Random Forest + TF-IDF | 0.9895 | 0.9891 |
| Random Forest + Count | 0.9893 | 0.9888 |
| LinearSVC + Count | 0.9876 | 0.9870 |
| LinearSVC + Word2Vec | 0.9713 | 0.9700 |
| Random Forest + Word2Vec | 0.9678 | 0.9661 |
| Naive Bayes + Count | 0.9572 | 0.9552 |
| Naive Bayes + TF-IDF | 0.9556 | 0.9535 |
| Naive Bayes + Word2Vec | 0.9068 | 0.9048 |

The winner, LinearSVC on TF-IDF features, scores 0.99 precision and 0.99 recall on both
classes (4,696 fake and 4,284 real articles in the test split).

Two things are worth reading off the table:

- The representation matters more than the classifier. TF-IDF beats a plain count on
  every classifier, and Word2Vec, which averages word vectors and discards word order,
  lands below both bag-of-words methods.
- Naive Bayes loses about four points to a linear SVM on the same TF-IDF features. Its
  independence assumption is a poor fit for text, where words co-occur.

## The generalisation check

A 99.4% score on a held-out split of the same dataset is easy to over-trust. The corpus
pairs one wire service against a set of fake-news sites, so datelines, vocabulary and
formatting can leak the label. The cleaning step already removes the `(Reuters) -`
dateline for that reason, but it cannot remove everything.

So the trained model is run unchanged on a second, independent labelled set of 4,009
articles (included in this repo):

| Metric | In-dataset test split | Independent set |
| --- | --- | --- |
| Accuracy | 0.9938 | 0.7570 |
| F1 score | 0.9935 | 0.6669 |

The drop from 99.4% to 75.7% is the honest headline of this project. The model generalises
well beyond chance but a real share of its in-dataset accuracy comes from source-specific
cues rather than from the writing itself. The next step that would move the needle is
training on source-balanced data and re-testing on this set.

## Dataset

Training data is the [Fake and Real News dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
(ISOT, CC BY-NC-SA 4.0): 23,481 fake and 21,417 real articles with title, text, subject
and date.

It is **not committed here**, because the two CSVs are 117 MB together and the licence
does not ask for redistribution. Download them with:

```bash
pip install kagglehub
python download_data.py
```

`News_dataset/fake_data.csv` (4,009 articles, columns `Headline`, `Body`, `Label`) is
committed, because it is the independent set used for the generalisation check above.

## Run it

```bash
pip install -r requirements.txt
python download_data.py
jupyter notebook project.ipynb
```

## What is in the notebook

| Section | Contents |
| --- | --- |
| 1 | Imports and setup |
| 2 | Loading both CSVs, labelling, shuffling, text cleaning (lowercase, URLs, HTML, Reuters dateline, non-letters) |
| 3 | Train/test split |
| 4 | Three feature sets: CountVectorizer, TF-IDF (1-2 grams, 10k features), averaged Word2Vec (100d) |
| 5 | Training and evaluation of the nine model/feature combinations |
| 6 | Results comparison table |
| 7 | Classification report and confusion matrix for the best model |
| 8 | F1 comparison chart across all nine models |
| 9 | Generalisation check on the independent dataset |

## Stack

Python, pandas, NumPy, scikit-learn, gensim (Word2Vec), matplotlib, seaborn.

---

Rowan Mahmoud
