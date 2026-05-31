import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from interface.embedding import ImageEmbedding

class MobileNet(ImageEmbedding):
    def __init__(
        self,
        model_path: str = 'mobilenetv3_small_100.lamb_in1k',
        resize_size: tuple[int, int] = (640, 640),
        target_indices: list[int] = [2, 3],
        pooling_size: int = 3,
    ):
        self.model = timm.create_model(
            model_path,
            pretrained=True,
            features_only=True,
        ).eval()
        data_config = timm.data.resolve_model_data_config(self.model) #type: ignore
        if resize_size:
            self.transform = nn.UpsamplingBilinear2d(tuple(resize_size))
        else:
            self.transform = None
        self.target_indices = target_indices
        self.pooling = nn.AvgPool2d(
            pooling_size, 
            stride=1, 
            padding=(pooling_size - 1)//2
        )

    @torch.inference_mode()
    def extract(self, image: torch.Tensor) -> torch.Tensor:
        if self.transform:
            image = self.transform(image)
        output = self.model(image)
        features = []
        for index in self.target_indices:
            features.append(output[index])
        return self._concat_feature(features)

    def _concat_feature(self, features):
        h = max([f.shape[2] for f in features])
        w = max([f.shape[3] for f in features])
        buf = []
        for feature in features:
            feature = self.pooling(feature)
            feature = F.interpolate(feature, size=(h, w), mode="bilinear", align_corners=False)
            buf.append(feature)
        feature = torch.cat(buf, dim=1) #type: ignore
        _, C, _, _ = feature.shape
        feature = feature.permute(0, 2, 3, 1).reshape(-1, C)
        return feature
        
if __name__ == "__main__":
    from time import perf_counter
    embedding = MobileNet(model_path="timm/mobilenetv3_large_100.ra_in1k")

    x = torch.rand(1, 3, 1024, 1024)
    start = perf_counter()
    y = embedding.extract(x)
    end = perf_counter()
    print(f"Time: {end - start:.4f}s")
    print(y.shape)