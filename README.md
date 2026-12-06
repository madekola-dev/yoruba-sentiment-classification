# Sentiment Classification of Yoruba Social Media Text Using Machine Learning

## 1. Project Overview

This project develops a machine learning system for classifying Yoruba social media text into three sentiment categories:

- Positive
- Negative
- Neutral

The project uses the Yoruba subset of the AfriSenti dataset and explores traditional machine learning approaches for low-resource language sentiment analysis.

The selected model is a Linear Support Vector Machine (Linear SVM) implemented using a scikit-learn pipeline.

## 2. Dataset

The dataset is obtained from the AfriSenti repository:

https://github.com/afrisenti-semeval/afrisent-semeval-2023/tree/main/data

The Yoruba subset contains three original data splits:

| Split | Samples |
|---|---:|
| Training | 8,522 |
| Development | 2,090 |
| Test | 4,515 |
| Total | 15,127 |

An exact train-development overlap investigation identified 237 overlapping tweets. These records were excluded from the development data used for model selection, resulting in 1,853 development samples.

The original dataset files were preserved.

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF vectorization
- FastAPI
- Pydantic
- Joblib
- Pytest

## 4. Project Structure

```text
yoruba_sentiment_project/
│
├── app/
│   └── main.py
│
├── data/
│   └── raw/
│       └── yor/
│           ├── train.tsv
│           ├── dev.tsv
│           └── test.tsv
│
├── models/
│   └── final_model.joblib
│
├── notebooks/
│   └── yoruba_sentiment_project.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── data_utils.py
│   └── predictor.py
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
├── .gitignore
└── README.md


## 5. Model Development

Three machine learning algorithms were evaluated:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine

TF-IDF with unigram and bigram features was combined with nine linguistic features: word count, character count, average word length, punctuation, hashtags, mentions, URLs, Yoruba diacritics and emojis.

A ColumnTransformer combined text and numerical features. Hyperparameter tuning used stratified five-fold cross-validation with Macro F1 as the selection metric.

The Linear SVM was selected based on its cross-validation and development-set performance.

## 6. Final Test Results

The selected model achieved the following results on the untouched test set:

| Metric | Score |
|---|---:|
| Accuracy | 0.7451 |
| Macro Precision | 0.7267 |
| Macro Recall | 0.7302 |
| Macro F1 | 0.7272 |

The model exceeded the project's target Macro F1 score of 0.60.

## 7. Installation

Clone or download the project and navigate to its root directory.

Create a virtual environment:

~~~bash
python -m venv venv
~~~

Activate it on Windows:

~~~bash
venv\Scripts\activate
~~~

On Linux or macOS:

~~~bash
source venv/bin/activate
~~~

Install dependencies:

~~~bash
pip install -r requirements.txt
~~~

Ensure that the dataset files and trained model are present in their respective directories.

## 8. Running the API

From the project root, start the FastAPI application:

~~~bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
~~~

API address: http://127.0.0.1:8000

Interactive API documentation: http://127.0.0.1:8000/docs

## 9. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Model health status |
| POST | /predict | Predict sentiment |

Example prediction request:

~~~json
{
  "text": "Mo nifẹ pupọ si orin yii!"
}
~~~

Example response:

~~~json
{
  "text": "Mo nifẹ pupọ si orin yii!",
  "sentiment": "positive"
}
~~~

The API rejects empty, whitespace-only and missing text inputs.

## 10. Running Tests

From the project root, execute:

~~~bash
pytest -v tests/test_api.py
~~~

The test suite contains six tests covering the root endpoint, health endpoint, prediction endpoint and invalid input handling.

## 11. Reproducibility

The trained pipeline is saved using Joblib at:

`models/final_model.joblib`

The pipeline contains the fitted TF-IDF vectorizer, numerical feature extraction, preprocessing and trained classifier.

The custom transformer in `src/preprocessing.py` must remain importable when loading the saved model. Only load model artifacts from trusted sources.

## 12. Limitations

- The model is trained specifically on the Yoruba subset of AfriSenti and may not generalize to other languages.
- Informal spelling, code-switching, slang, sarcasm and contextual expressions may affect predictions.
- The dataset may not represent all Yoruba speakers or communication settings.
- Some negative expressions are misclassified, demonstrating limitations in the model's ability to capture sentiment from context.

## 13. Acknowledgements

This project uses the AfriSenti dataset developed for sentiment analysis in African languages.

Dataset repository:

https://github.com/afrisenti-semeval/afrisent-semeval-2023
