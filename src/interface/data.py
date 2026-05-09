from dataclasses import dataclass
import torch

@dataclass
class DataEntry:
    path: str
    img: torch.Tensor
    patch: torch.Tensor