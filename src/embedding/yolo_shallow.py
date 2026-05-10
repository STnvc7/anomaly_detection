from tabnanny import verbose
from ultralytics import YOLO #type: ignore
import torch
import torch.nn.functional as F

from interface.embedding import ImageEmbedding

class YOLOShallowEmbedding(ImageEmbedding):
    def __init__(
        self,
        model_path: str = "yolo26s-seg.pt",
        target_indices: list[int] = [6, 8]
    ):
        model = YOLO(model_path)
        for idx in target_indices:
            model.model.model[idx].register_forward_hook(self.hook_fn(idx))

        self.model = model
        self.features = []
            
    def hook_fn(self, name):
        def hook(module, input, output):
            self.features.append(output.detach())
        return hook

    def extract(self, image: torch.Tensor) -> torch.Tensor:
        self.features.clear()
        with torch.no_grad():
            _ = self.model(image, verbose=False)

        max_height = max([f.shape[2] for f in self.features])
        max_width = max([f.shape[3] for f in self.features])

        features = []
        for feature in self.features:
            feature = F.interpolate(feature, size=(max_height, max_width), mode="bilinear", align_corners=False)
            features.append(feature)
        
        features = torch.cat(features, dim=1)
        _, C, _, _ = features.shape
        features = features.permute(0, 2, 3, 1).reshape(-1, C)
        return features

