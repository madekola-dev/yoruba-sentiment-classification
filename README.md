# Sentiment Classification of Yoruba Social Media Text Using Classical Machine Learning

## 1. Project Overview

This project develops a machine learning system for classifying Yoruba social media text into three sentiment categories:

- Positive
- Negative
- Neutral

Using the Yoruba subset of the AfriSenti dataset, the project investigates classical machine learning approaches for sentiment analysis in a low-resource language.

Three classification algorithms were evaluated, with a Linear Support Vector Machine (Linear SVM), implemented using a scikit-learn pipeline, selected as the final model.

### Live Application and API
![alt text](image.png)

- **Live application:** https://yoruba-sentiment-classifier-v1.streamlit.app/
- **Backend API:** https://yoruba-sentiment-classification.onrender.com/
- **Interactive API documentation:** https://yoruba-sentiment-classification.onrender.com/docs

## 2. Dataset

The dataset is obtained from the [AfriSenti repository](https://github.com/afrisenti-semeval/afrisent-semeval-2023/tree/main/data).

The Yoruba subset contains three original data splits:

| Split | Samples |
|---|---:|
| Training | 8,522 |
| Development | 2,090 |
| Test | 4,515 |
| **Total** | **15,127** |

An exact train-development overlap investigation identified 237 overlapping tweets. These records were excluded from the development data used for model selection, resulting in 1,853 development samples.

The original dataset files were preserved.

The training set contains three sentiment classes:

| Sentiment | Samples | Percentage |
|---|---:|---:|
| Positive | 3,542 | 41.56% |
| Neutral | 3,108 | 36.47% |
| Negative | 1,872 | 21.97% |

## 3. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF vectorization
- FastAPI
- Streamlit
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
```

## 5. Model Development

Three machine learning algorithms were evaluated:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Linear Support Vector Machine

The feature extraction process combines TF-IDF unigram and bigram features with nine numerical features:

- Word count
- Character count
- Average word length
- Punctuation count
- Hashtag count
- Mention count
- URL count
- Yoruba diacritic count
- Emoji count

A scikit-learn `ColumnTransformer` combines the text and numerical features into a unified representation.

Hyperparameter tuning used stratified five-fold cross-validation, with macro F1 as the selection metric.

The selected model was Linear SVM with:

- `C=0.5`
- `class_weight="balanced"`
- `max_iter=50000`

The model was selected based on its cross-validation and development-set performance.

## 6. Final Test Results

The selected model was evaluated on the untouched test set.

| Metric | Score |
|---|---:|
| Accuracy | 0.7451 |
| Macro Precision | 0.7267 |
| Macro Recall | 0.7302 |
| Macro F1 | 0.7272 |

Per-class F1 scores:

| Sentiment | F1-score |
|---|---:|
| Negative | 0.64 |
| Neutral | 0.73 |
| Positive | 0.81 |

The model achieved a macro F1 score above the project's target of 0.60. Its strongest performance was on positive sentiment, while negative sentiment remained more challenging to classify.

## 7. Installation

Clone or download the repository and navigate to its root directory.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Ensure that the required dataset files and trained model are available in their respective directories.

## 8. Running the API Locally

From the project root, start the FastAPI application:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API address:

http://127.0.0.1:8000

Interactive API documentation:

http://127.0.0.1:8000/docs

## 9. Running the Streamlit Frontend

The project includes a Streamlit interface that allows users to enter Yoruba text and view the predicted sentiment.

First, ensure the FastAPI backend is running locally.

In a separate terminal, navigate to the project root, activate your virtual environment, and run:

```bash
streamlit run streamlit_app.py
```

Streamlit will launch the application in your default browser. The frontend communicates with the FastAPI backend to obtain sentiment predictions.

For local development, ensure the frontend's API URL points to:

```text
http://127.0.0.1:8000/predict
```

## 10. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Model health status |
| POST | `/predict` | Predict sentiment |

Example prediction request:

```json
{
    "text": "Mo nifẹ pupọ si orin yii!"
}
```

Example response:

```json
{
    "text": "Mo nifẹ pupọ si orin yii!",
    "sentiment": "positive"
}
```

The API validates incoming text and rejects empty, whitespace-only, and missing text inputs.

## 11. Running Tests

From the project root, execute:

```bash
pytest -v tests/test_api.py
```

The tests cover the root endpoint, health endpoint, prediction endpoint, and invalid input handling.

## 12. Reproducibility

The trained pipeline is saved using Joblib at:

```text
models/final_model.joblib
```

The saved pipeline contains the fitted feature extraction components and trained classifier.

The custom transformer in `src/preprocessing.py` must remain importable when loading the saved model. Only load model artifacts from trusted sources.

## 13. Limitations

- The model is trained specifically on the Yoruba subset of AfriSenti and may not generalize to other languages.
- Informal spelling, code-switching, slang, sarcasm, and contextual expressions may affect predictions.
- The dataset may not represent all Yoruba speakers or communication settings.
- Negative sentiment is more challenging to classify than positive sentiment, indicating limitations in capturing sentiment from context.

## 14. Acknowledgements

This project uses the AfriSenti dataset developed for sentiment analysis in African languages.

Dataset repository:

https://github.com/afrisenti-semeval/afrisent-semeval-2023



## 15. AI Use Disclosure

Generative AI tools, including ChatGPT, were used as supplementary aids during this project for technical explanations, debugging assistance, code suggestions, and documentation refinement. All AI-assisted suggestions were reviewed, evaluated, and adapted where appropriate. The project implementation, experimental decisions, result interpretation, and final submission remain the author's responsibility.