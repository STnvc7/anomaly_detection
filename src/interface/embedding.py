from typing import Any
from abc import ABC, abstractmethod
import torch

class ImageEmbedding(ABC):
    @abstractmethod
    def extract(self, image: torch.Tensor) -> Any:
        """
        image: [B, C, H, W]
        return: [B, D]
        """
        pass