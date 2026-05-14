import timm
import torch

from interface.embedding import ImageEmbedding

class ConvNextEmbedding(ImageEmbedding):
    def __init__(self, model_path: str='convnextv2_atto.fcmae'):
        self.model = timm.create_model(
            model_path,
            pretrained=True,
            num_classes=0,
        ).eval()
        data_config = timm.data.resolve_model_data_config(self.model) #type: ignore
        self.transform = timm.data.create_transform(**data_config, is_training=False) #type: ignore

    def extract(self, image: torch.Tensor) -> torch.Tensor:
        image = self.transform(image)
        with torch.no_grad():
            feature = self.model(image)
        return feature

if __name__ == "__main__":
    embedding = ConvNextEmbedding()
    print(embedding.model)