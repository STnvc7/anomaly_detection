import torch
import torch.nn as nn
import torch.nn.functional as F

import os
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils.plot import plot_anomaly_map
from data.datamodule import Entries
from interface.embedding import ImageEmbedding
from interface.sampler import Sampler
from interface.classifier import Classifier

class PatchCore2(Classifier):
    def __init__(
        self, 
        embedding: ImageEmbedding,
        sampler: Sampler,
        n_neighbors: int,
        exp_path: str,
    ):
        self.embedding = embedding
        self.sampler = sampler
        self.n_neighbors = n_neighbors
        self.exp_path = exp_path

    def fit(self, entries: Entries):
        embeddings = []
        print("Extracting embeddings...")
        counter = 0
        for entry in tqdm(entries):
            x = entry["img"].unsqueeze(0)
            feature = self.embedding.extract(x) #[B, D]
            embeddings.append(feature)
        embeddings = torch.cat(embeddings, dim=0) #type: ignore
        
        coreset = self.sampler.sample(embeddings)
        self.memory_bank = coreset
        return

    def predict(self, entries):
        print("Predicting...")
        for entry in tqdm(entries):
            self.predict_step(entry)
        return

    def predict_step(self, entry):
        feature = self.embedding.extract(entry["img"].unsqueeze(0)) #[B, D]

        distances = torch.cdist(feature, self.memory_bank, p=2.0)
        dist_vals, _ = torch.topk(distances, k=self.n_neighbors, largest=False)
        score = torch.sum(dist_vals, dim=-1)
        
        # distances = torch.cdist(feature, self.memory_bank, p=2.0)
        # _, indices = torch.topk(distances, k=self.n_neighbors, largest=False)
        # neighbor_features = self.memory_bank[indices]
        # vectors = torch.cat([feature.unsqueeze(1), neighbor_features], dim=1)
        # gram_matrix = torch.matmul(vectors, vectors.permute(0,2,1))
        # score = torch.sqrt(torch.linalg.det(gram_matrix) + 1e-6)
        
        f_size = int(score.shape[0] ** 0.5)
        score_map = score.reshape(f_size, f_size)
        img_h, img_w = entry["img"].shape[1], entry["img"].shape[2]
        score_map = F.interpolate(score_map[None,None,:,:], size=(img_h, img_w), mode="bilinear", align_corners=False)
        self.save_result(entry, score_map.squeeze())

        return

    def save_result(self, entry, score_map):
        fname = os.path.basename(entry["path"])
        fpath = os.path.join(self.exp_path, "result", f"{fname}.png")
        os.makedirs(os.path.dirname(fpath), exist_ok=True)

        img = entry["img"].permute(1, 2, 0).cpu().numpy()
        img = (img - img.min()) / (img.max() - img.min())

        fig = plot_anomaly_map(img, score_map)
        fig.savefig(fpath)
        plt.close(fig)