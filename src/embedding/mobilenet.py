import timm
import torch

from interface.embedding import ImageEmbedding

class MobileNetEmbedding(ImageEmbedding):
    def __init__(
        self,
        model_path: str = 'mobilenetv3_small_100.lamb_in1k',
        target_indices: list[int] = [2, 3],
    ):
        self.model = timm.create_model(
            model_path,
            pretrained=True,
            features_only=True,
        ).eval()
        data_config = timm.data.resolve_model_data_config(self.model) #type: ignore
        self.transform = timm.data.create_transform(**data_config, is_training=False) #type: ignore
        self.target_indices = target_indices

    @torch.inference_mode()
    def extract(self, image: torch.Tensor) -> torch.Tensor:
        image = self.transform(image)
        output = self.model(image)
        return output
        features = []
        for index in self.target_indices:
            features.append(output[index])
        return features

if __name__ == "__main__":
    embedding = MobileNetEmbedding(model_path="timm/mobilenetv3_large_100.ra_in1k")

    x = torch.rand(1, 3, 1024, 1024)
    y = embedding.extract(x)
    for feature in y:
        print(feature.shape)