from ultralytics import YOLO #type: ignore
import torch

from interface.embedding import ImageEmbedding

class YOLOEmbedding(ImageEmbedding):
    def __init__(self, model_path: str="yolo26s-seg.pt"):
        self.model = YOLO(model_path)

    def extract(self, image: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feature = self.model.embed(image, verbose=False)
        feature = torch.stack(feature)
        return feature
