import os
from abc import ABC, abstractmethod


class BaseProcessor(ABC):
    """
    Abstract Base Class for data processing.
    Ensures that any new dataset processor implements a consistent interface.
    """
    def __init__(self, config):
        self.config = config
        self.dataset_name = config['dataset_name']
        self.raw_path = os.path.join(config['data_base_path'], self.dataset_name, 'raw')
        self.processed_path = os.path.join(config['data_base_path'], self.dataset_name, 'processed')
        self.tokenized_path = os.path.join(self.processed_path, 'tokenized')

        os.makedirs(self.raw_path, exist_ok=True)
        os.makedirs(self.processed_path, exist_ok=True)

    @abstractmethod
    def create_sessions(self):
        """
        Reads raw log files, groups them into sessions (e.g., by time, process),
        and saves them to train.csv and test.csv in the processed directory.
        """
        pass

    @abstractmethod
    def preprocess_and_sanitize(self):
        """
        Applies regex or other rules to sanitize the content of train.csv and test.csv.
        """
        pass

    @abstractmethod
    def tokenize_dataset(self):
        """
        Tokenizes the preprocessed data using the specified model's tokenizer
        and saves the tokenized dataset.
        """
        pass

    def run(self):
        """
        Executes the full data processing pipeline.
        """
        print(f"--- Starting data processing for dataset: {self.dataset_name} ---")
        required = self.config.get("processed_required_files", ["train.csv", "test.csv"])
        required_paths = [os.path.join(self.processed_path, f) for f in required]
        processed_cache_valid = self._is_processed_cache_valid(required_paths)

        force = bool(self.config.get('force_reprocess_data', False))
        if force or not processed_cache_valid:
            print("Step 1: Creating sessions...")
            self.create_sessions()
            print("Step 2: Sanitizing data...")
            self.preprocess_and_sanitize()
            self._mark_processed_cache_complete()
        else:
            print(
                "Skipping session creation and sanitization because the processed "
                "cache manifest matches the current input and configuration."
            )

        if force or not self._is_tokenized_cache_valid():
            print("Step 3: Tokenizing dataset...")
            self.tokenize_dataset()
        else:
            print(
                "Skipping tokenization because the tokenized cache is complete and "
                "matches the current preprocessing/tokenizer fingerprint."
            )
        print("--- Data processing complete. ---")

    def _is_processed_cache_valid(self, required_paths):
        """Hook for processors with content-aware cache validation."""
        return all(os.path.isfile(path) for path in required_paths)

    def _mark_processed_cache_complete(self):
        """Hook called only after session creation and sanitization succeed."""
        return None

    def _is_tokenized_cache_valid(self):
        """Hook for processors with a tokenized-dataset completion marker."""
        return os.path.isdir(self.tokenized_path)
