# Task 2: Multi-Class Text Sentiment Classifier

This task maps text statements to three classes: `positive`, `neutral`, and `negative`.

The code uses a scikit-learn pipeline. The pipeline changes text into TF-IDF features. A balanced logistic regression model then predicts the class.

## Method

The TF-IDF vectorizer uses single words and two-word groups. It gives less weight to words that occur in many documents.

The classifier learns from labeled text. The training function uses a stratified split. This split keeps each class in the training and test data when the data set permits it.

The evaluation function reports precision, recall, F1 score, macro F1 score, weighted F1 score, and a confusion matrix.

| Part | Function |
|---|---|
| Input | CSV file with `text` and `label` columns |
| Features | TF-IDF values for single words and two-word groups |
| Classifier | Balanced logistic regression |
| Evaluation | Per-class scores, macro F1, weighted F1, and a confusion matrix |
| Image output | `confusion_matrix.png` |

The sample data set is small. Use a larger, labeled data set for a real application.

## Run the demo

Change to this task folder.

```bash
cd task-2-sentiment-classifier
```

Run the demo with the sample data.

```bash
python3 demo.py --csv sample_data.csv --output-dir outputs
```

The command writes `outputs/metrics.json` and `outputs/confusion_matrix.png`.

## CSV format

Use the column names `text` and `label`.

```csv
text,label
"The service was fast and helpful",positive
"The order arrived on Tuesday",neutral
"The application stopped responding",negative
```

## Python API

Import the functions from the task folder.

```python
from sentiment_classifier import load_dataset, train_and_evaluate

frame = load_dataset("sample_data.csv")
model, result = train_and_evaluate(frame)
print(result.macro_f1)
print(model.predict(["The onboarding was simple and helpful"]))
```

The classifier rejects empty text, one-class training data, and lists with different lengths.

## References

[1]: https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction "scikit-learn text feature extraction"
[2]: https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html "TfidfVectorizer API"
[3]: https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html "LogisticRegression API"
[4]: https://scikit-learn.org/stable/modules/model_evaluation.html "scikit-learn model evaluation"

The code follows the public scikit-learn references for text features [1] [2], logistic regression [3], and model evaluation [4].
