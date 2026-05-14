from typing import Any
from abc import ABC, abstractmethod
import torch

class Sampler(ABC):
    @abstractmethod
    def sample(self, x: torch.Tensor) -> Any:
        """
        image: [B, D]
        return: [num_samples, D]
        """
        pass