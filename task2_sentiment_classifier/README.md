# Task 2 — Intelligent Multi-Class Natural Language Text Sentiment Classifier

This task implements a complete, reproducible text-classification workflow for mapping unstructured statements to three sentiment classes: **positive**, **neutral**, and **negative**. The solution uses a scikit-learn pipeline so that text preprocessing and model inference remain consistent between training and prediction.

## Method

The classifier converts text into normalized unigram and bigram TF-IDF features. TF-IDF reduces the influence of terms that occur in many documents while preserving terms that are informative within a document. A balanced multinomial logistic-regression classifier then learns the relationship between those features and sentiment labels. The evaluation stage reports per-class precision, recall, F1-score, macro F1, weighted F1, and a confusion matrix.

> The included corpus is a small demonstration dataset. Replace it with a larger, domain-specific labeled corpus before making production decisions.

| Component | Implementation |
|---|---|
| Input format | CSV with `text` and `label` columns |
| Text features | Unicode-aware TF-IDF, unigrams and bigrams |
| Classifier | Balanced logistic regression |
| Evaluation | Stratified holdout, per-class F1, macro F1, weighted F1, confusion matrix |
| Visual output | `confusion_matrix.png` |

## Run the demo

From this directory, run:

```bash
python3 demo.py --csv sample_data.csv --output-dir outputs
```

The command creates `outputs/metrics.json` and `outputs/confusion_matrix.png`. A custom dataset must contain the following columns:

```csv
text,label
"The service was fast and helpful",positive
"The order arrived on Tuesday",neutral
"The application stopped responding",negative
```

The reusable API is also available from Python:

```python
from task2_sentiment_classifier.sentiment_classifier import load_dataset, train_and_evaluate

frame = load_dataset("sample_data.csv")
model, result = train_and_evaluate(frame)
print(result.macro_f1)
print(model.predict(["The onboarding was simple and helpful"]))
```

## Design notes

The train/test split is stratified so that each sentiment class is represented in both partitions when the dataset is sufficiently large. The random seed is fixed for reproducibility. The model validates input lengths, prevents inference before fitting, and rejects empty or single-class training data. The small built-in corpus is intended as a smoke-test fixture rather than a statistically representative benchmark.

## References

[1]: https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction "scikit-learn text feature extraction"
[2]: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html "TfidfVectorizer API"
[3]: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html "LogisticRegression API"
[4]: https://scikit-learn.org/stable/modules/model_evaluation.html "scikit-learn model evaluation"

The implementation follows the public scikit-learn documentation for [TF-IDF text features][1] [2], [logistic regression][3], and [classification metrics][4].
