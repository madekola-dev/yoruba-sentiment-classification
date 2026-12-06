
from pathlib import Path
import pandas as pd


class DatasetLoader:
    """Load the official Yoruba sentiment dataset splits."""

    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.allowed_splits = {"train", "dev", "test"}

    def load_split(self, split_name):
        if split_name not in self.allowed_splits:
            raise ValueError(
                f"Invalid split: {split_name}. "
                f"Choose from {self.allowed_splits}."
            )

        file_path = self.data_dir / f"{split_name}.tsv"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {file_path}"
            )

        return pd.read_csv(file_path, sep="\t")


class DataValidator:
    """Validate the structure and contents of sentiment datasets."""

    REQUIRED_COLUMNS = {"tweet", "label"}
    VALID_LABELS = {"positive", "negative", "neutral"}

    def validate(self, dataframe):
        missing_columns = (
            self.REQUIRED_COLUMNS - set(dataframe.columns)
        )

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        if dataframe[list(self.REQUIRED_COLUMNS)].isnull().any().any():
            raise ValueError(
                "Dataset contains missing values."
            )

        invalid_labels = (
            set(dataframe["label"].unique()) - self.VALID_LABELS
        )

        if invalid_labels:
            raise ValueError(
                f"Invalid sentiment labels: {invalid_labels}"
            )

        return True
