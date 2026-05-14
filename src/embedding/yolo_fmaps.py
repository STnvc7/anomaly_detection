from numpy import pad
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics import YOLO #type: ignore

class YOLOFeatureMap(nn.Module):
    def __init__(
        self,
        model_path: str = "yolo26s-seg.pt",
        target_indices: list[int] = [6, 8],
        random_projection: bool = True,
        source_dimension: int = 768,
        target_dimension: int = 128,
        pooling_size: int = 3,
    ):
        super().__init__()
        full_model = YOLO(model_path).model
        
        max_idx = max(target_indices)
        self.layers = nn.ModuleList([full_model.model[i] for i in range(max_idx + 1)]) #type: ignore
        self.target_indices = sorted(target_indices)
        self.random_projection = random_projection
        if self.random_projection:
            self.proj_matrix = nn.Parameter(torch.randn(source_dimension, target_dimension))
        self.pooling = nn.AvgPool2d(pooling_size, stride=1, padding=(pooling_size-1) // 2)

    @torch.inference_mode()
    def extract(self, x):
        features = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.target_indices:
                features.append(x)
        feature = self._concat_feature(features)
        if self.random_projection:
            feature = torch.matmul(feature, self.proj_matrix)
        return feature

    def _concat_feature(self, features):
        max_height = max([f.shape[2] for f in features])
        max_width = max([f.shape[3] for f in features])
        buf = []
        for feature in features:
            feature = self.pooling(feature)
            feature = F.interpolate(feature, size=(max_height, max_width), mode="bilinear", align_corners=False)
            buf.append(feature)
        feature = torch.cat(buf, dim=1) #type: ignore
        _, C, _, _ = feature.shape
        feature = feature.permute(0, 2, 3, 1).reshape(-1, C)
        return feature

        
if __name__ == "__main__":
    import time
    model = YOLOFeatureMap()
    x = torch.randn(1, 3, 640, 640)
    start = time.time()
    features = model.extract(x)
    end = time.time()
    print(f"Time: {end - start:.4f}s")
    print(features.shape)