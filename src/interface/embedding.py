from abc import ABC, abstractmethod
import torch

class ImageEmbedding(ABC):
    @abstractmethod
    def extract(self, image: torch.Tensor) -> torch.Tensor:
        """
        image: [B, C, H, W]
        return: [B, D]
        """
        pass