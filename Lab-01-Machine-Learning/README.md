# Lab 01 – Sentiment Analysis Using Traditional Machine Learning

## Laboratory Session
**Lab 1:** Sentiment Analysis Using Traditional Machine Learning
**Topic:** Text preprocessing, Bag-of-Words / TF-IDF and machine learning
**Tools:** Python, Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, Seaborn

## Objective
Practise basic NLP tasks by building a complete sentiment classification pipeline with classical machine learning: cleaning raw text, turning it into numerical features, training classifiers, and evaluating them. This lab sets a pre-LLM baseline for later labs and shows the limits of models that do not understand context.

## Tasks and Implementation
All work is in [`notebooks/lab1_sentiment.ipynb`](notebooks/lab1_sentiment.ipynb).

| # | Task | Implementation |
|---|---|---|
| 1 | Load the dataset | [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences): Amazon, IMDb and Yelp files combined into one DataFrame (3,000 sentences, 1,500 positive / 1,500 negative) |
| 2 | Preprocess the text | Lowercasing, expanding negative contractions (`don't` → `do not`), removing punctuation (keeping letters and digits), normalising whitespace, creating a `clean_text` column, and comparing before/after statistics |
| 3 | Explore the data | Positive/negative examples, class balance per source, sentence-length distribution, most frequent words per class (NLTK stop words, with negations kept) |
| 4 | Split the dataset | 80/20 stratified split (2,400 train / 600 test, `random_state=42`) |
| 5 | Bag-of-Words | `CountVectorizer` with unigrams + bigrams (21,184 features), fitted on the training set only; TF-IDF built for comparison |
| 6 | Train ML models | Logistic Regression, Linear SVM and Multinomial Naive Bayes, each on BoW and TF-IDF (6 models) |
| 7 | Evaluate | Accuracy, Precision, Recall, F1, classification report, confusion matrix, most influential features, misclassified examples |
| 8 | Test on new sentences | A `predict_sentiment()` function that applies the same preprocessing to unseen sentences |

**Key preprocessing step: negation handling**
```python
text = re.sub(r"won't", "will not", text)
text = re.sub(r"can't", "can not", text)
text = re.sub(r"n't\b", " not", text)        # didn't -> did not
text = re.sub(r"[^a-z0-9\s]", " ", text)     # then remove punctuation
```
Removing punctuation directly would turn *"doesn't"* into *"doesn t"* and lose the word *not*, which reverses the meaning of a sentence.

## Results and Evidence

### Model comparison

| Features | Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **TF-IDF** | **Linear SVM** | **0.845** | **0.827** | **0.873** | **0.849** |
| BoW | Logistic Regression | 0.840 | 0.825 | 0.863 | 0.844 |
| BoW | Linear SVM | 0.835 | 0.821 | 0.857 | 0.839 |
| TF-IDF | Logistic Regression | 0.830 | 0.800 | 0.880 | 0.838 |
| TF-IDF | Naive Bayes | 0.825 | 0.814 | 0.843 | 0.828 |
| BoW | Naive Bayes | 0.822 | 0.810 | 0.840 | 0.825 |

![Model comparison](screenshots/fig_04_task-7-evaluate-model-performance.png)

### Confusion matrix (best model)
![Confusion matrix](screenshots/fig_05_task-7-evaluate-model-performance.png)

### Most influential features (Logistic Regression, BoW)
![Influential features](screenshots/fig_06_task-7-evaluate-model-performance.png)

### Data exploration
| Class balance per source | Sentence length by sentiment |
|---|---|
| ![Class balance](screenshots/fig_01_task-3-explore-the-text-data.png) | ![Sentence length](screenshots/fig_02_task-3-explore-the-text-data.png) |

![Top words per class](screenshots/fig_03_task-3-explore-the-text-data.png)

### Testing on new sentences

| Sentence | Prediction | Correct? |
|---|---|---|
| I would definitely recommend this place to my friends. | Positive | ✅ |
| Worst purchase I have ever made. Total waste of money. | Negative | ✅ |
| The movie was not good at all. | Negative | ✅ |
| Not bad, actually pretty decent. | Negative | ❌ double negation |
| The plot was predictable but the acting was brilliant. | Negative | ❌ mixed sentiment |
| Oh great, it broke after one day. | Positive | ❌ sarcasm |

## Observations
- **All six models scored 82–85% accuracy.** Linear SVM with TF-IDF was best (84.5%, F1 0.849). The choice of features mattered less than expected: BoW and TF-IDF performed within about 1% of each other.
- **Negation is the strongest signal.** *"not"* appeared about 4× more often in negative reviews (463 vs 119), and the bigram *"not good"* became one of the strongest negative features. Keeping negations during preprocessing and adding bigrams improved accuracy by about 1–2%.
- **Recall is higher than precision for every model**, so the models lean slightly towards predicting *positive*.
- **Sentence length carries no signal:** positive and negative sentences average about 12 words each.
- **The failures show the limits of bag-of-words.** The model cannot handle double negation, contrast ("…but…") or sarcasm, because it ignores word order and context.

**Challenges encountered**
- **Silent data loss when loading.** By default, `pandas.read_csv` loaded only **748 of the 1,000 IMDb rows**, with no error. Some reviews contain a `"` character, which pandas treated as the start of a quoted field. Fixed with `quoting=csv.QUOTE_NONE`, and verified by checking the row counts (1,000 per source).
- **Empty sentences after cleaning.** An early version removed digits as well, which turned two reviews that just said *"10/10"* into empty strings. Digits are now kept.

## Learning Outcomes
- Built an end-to-end NLP pipeline: loading → cleaning → feature extraction → training → evaluation → inference.
- Learned why preprocessing choices must suit the task: standard steps such as stop-word or punctuation removal can delete the words that carry sentiment.
- Understood the difference between Bag-of-Words and TF-IDF, and why the vectorizer must be fitted on training data only, to avoid data leakage.
- Compared classifiers using accuracy, precision, recall, F1 and confusion matrices, and interpreted a linear model through its coefficients.
- Learned to verify data at every stage, since silent errors (like the lost IMDb rows) produce plausible but wrong results.
- Saw first-hand why context-aware models (Transformers and LLMs, covered in later labs) are needed for sarcasm, contrast and negation.

## How to Run
```bash
cd Lab-01-Machine-Learning
pip install -r requirements.txt
```
Open `notebooks/lab1_sentiment.ipynb` and run all cells. The dataset is included in `data/`.

## Folder Contents
```
Lab-01-Machine-Learning/
├── README.md
├── requirements.txt
├── data/                 # UCI dataset (Amazon, IMDb, Yelp)
├── notebooks/
│   └── lab1_sentiment.ipynb
└── screenshots/          # figures exported from the notebook
```