from typing import Any
from abc import ABC, abstractmethod
import torch

class Classifier(ABC):
    @abstractmethod
    def fit(self, entries) -> Any:
        pass

    @abstractmethod
    def predict(self, entries) -> Any:
        pass
