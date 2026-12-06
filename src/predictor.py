import pandas as pd

class SentimentPredictor:
    """Encapsulates sentiment prediction using a trained pipeline."""

    def __init__(self, model):
        self.model = model

    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        input_data = pd.DataFrame({"tweet": [text]})
        prediction = self.model.predict(input_data)[0]

        return str(prediction)
