from sklearn.svm import OneClassSVM
import torch
import torch.nn.functional as F

import os
import joblib
from tqdm import tqdm
import matplotlib.pyplot as plt
from faiss import Kmeans

from datamodule.patch import Entries
from interface.embedding import ImageEmbedding
from interface.classifier import Classifier

class EntireOCSVM(Classifier):
    def __init__(
        self, 
        embedding: ImageEmbedding,
        source_dimension: int,
        target_dimension: int,
        nu: float, 
        kernel: str, 
        gamma: str,
        degree: int,
        exp_path: str,
    ):
        self.embedding = embedding
        self.proj_matrix = torch.randn(source_dimension, target_dimension)
        self.classifier = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma, degree=degree)
        self.fitted_classifier = None
        self.exp_path = exp_path

    def fit(self, entries: Entries):
        embeddings = []
        print("Extracting embeddings...")
        for entry in tqdm(entries):
            embedding = self.embedding.extract(entry["img"].unsqueeze(0)) #[B, D]
            embedding = torch.matmul(embedding, self.proj_matrix) #[B, target_dimension]
            embeddings.append(embedding)
        embeddings = torch.cat(embeddings, dim=0)
        num_cluster = int(embeddings.shape[0] * 0.01)
        clusters = self.build_cluster(embeddings, num_cluster, 20)
        print(f"Fitting OCSVM...: {clusters.shape}")
        model = self.classifier.fit(clusters)
        print("Model fitted.")
        
        self.save_model(model)
        self.fitted_classifier = model
        return

    def build_cluster(self, x, num_clusters, n_iter):
        kmeans = Kmeans(x.shape[-1], num_clusters, niter=n_iter, verbose=False)
        kmeans.train(x)
        return kmeans.centroids

    def save_model(self, model):
        fpath = os.path.join(self.exp_path, "model", "model.pkl")
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        joblib.dump(model, fpath)
        return

    def load_model(self):
        fpath = os.path.join(self.exp_path, "model", "model.pkl")
        if not os.path.exists(fpath):
            raise ValueError(f"Model not found at {fpath}")
        self.fitted_classifier = joblib.load(fpath)
        return

    def predict(self, entries):
        print("Predicting...")
        for entry in tqdm(entries):
            self.predict_step(entry)
        return

    def predict_step(self, entry):
        embedding = self.embedding.extract(entry["img"].unsqueeze(0)) #[B, D]
        embedding = torch.matmul(embedding, self.proj_matrix) #[B, target_dimension]
        
        if self.fitted_classifier is None:
            raise ValueError("Classifier not fitted yet")
        
        scores = self.fitted_classifier.decision_function(embedding)
        scores = -1 * scores
        scores = torch.from_numpy(scores) #type: ignore
        f_size = int(scores.shape[0] ** 0.5)
        score_map = scores.reshape(f_size, f_size)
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
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        
        ax[0].imshow(img)
        ax[1].imshow(img)

        # vmin, vmax は実験結果を見て固定すると、画像間での比較がしやすくなります
        im = ax[1].imshow(score_map, cmap='jet', alpha=0.5, vmin=0, vmax=score_map.max())
        # ax[1].set_title(f"Anomaly Score Map (Max: {score_map.max():.2f})")
        
        # fig.colorbar(im, ax=ax[1])
        
        plt.savefig(fpath)
        plt.close()