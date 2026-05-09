from typing import Any
from abc import ABC, abstractmethod
import torch
from data.datamodule import Entries

class Classifier(ABC):
    @abstractmethod
    def fit(self, entries: Entries) -> Any:
        pass

    @abstractmethod
    def predict(self, entries: Entries) -> Any:
        pass
