import torch
import torch.nn.functional as F
from tqdm import tqdm


class KCenterSampler:
    def __init__(self, num_samples, reduction_rate):
        self.num_samples = num_samples
        self.reduction_rate = reduction_rate

    def sample(self, x):
        if self.reduction_rate:
            N= int(x.shape[0] * self.reduction_rate)
            perm = torch.randperm(x.shape[0])
            sampled_indices = perm[:N]
            x = x[sampled_indices]
        
        if isinstance(self.num_samples, int):
            num_samples = self.num_samples
        else:
            num_samples = int(self.num_samples * x.shape[0])
        
        center_index = 0
        min_distance = torch.Tensor([torch.inf])
        selected_indexes = []
        print("Sampling...")
        for _ in tqdm(range(num_samples)):
            # 中心と各データのユークリッド距離を計算
            distance = F.pairwise_distance(x, x[center_index])
            min_distance = torch.minimum(min_distance, distance) #type: ignore
            # 中心から一番遠いデータを次の中心とする
            center_index = int(torch.argmax(min_distance).item()) #type: ignore
            selected_indexes.append(center_index)
            # 一度中心としたデータの距離は以後使わない
            min_distance[selected_indexes] = 0
        
        return x[selected_indexes]