
import re
import unicodedata
import numpy as np
import emoji

from sklearn.base import BaseEstimator, TransformerMixin


class YorubaTextFeatures(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = np.asarray(X).ravel()
        features = []

        for text in texts:
            text = str(text)

            words = text.split()

            word_count = len(words)
            character_count = len(text)

            average_word_length = (
                np.mean([len(word) for word in words])
                if words else 0
            )

            punctuation_count = sum(
                unicodedata.category(char).startswith("P")
                for char in text
            )

            hashtag_count = len(re.findall(r"#\w+", text))
            mention_count = len(re.findall(r"@\w+", text))
            url_count = len(
                re.findall(r"https?://\S+|www\.\S+", text)
            )

            normalized_text = unicodedata.normalize("NFD", text)

            diacritic_count = sum(
                unicodedata.category(char) == "Mn"
                for char in normalized_text
            )

            emoji_count = emoji.emoji_count(text)

            features.append([
                word_count,
                character_count,
                average_word_length,
                punctuation_count,
                hashtag_count,
                mention_count,
                url_count,
                diacritic_count,
                emoji_count
            ])

        return np.asarray(features, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array([
            "word_count",
            "character_count",
            "average_word_length",
            "punctuation_count",
            "hashtag_count",
            "mention_count",
            "url_count",
            "diacritic_count",
            "emoji_count"
        ])
