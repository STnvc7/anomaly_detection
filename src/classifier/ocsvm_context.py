from sklearn.svm import OneClassSVM
import torch
import os
import joblib
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils.plot import plot_patch_result
from datamodule.patch import Entries
from interface.embedding import ImageEmbedding
from interface.classifier import Classifier

class ContextOCSVM(Classifier):
    def __init__(
        self, 
        embedding: ImageEmbedding,
        patch_size: tuple[int, int],
        nu: float, 
        kernel: str, 
        gamma: str,
        degree: int,
        exp_path: str,
    ):
        self.embedding = embedding
        self.patch_size = patch_size
        self.classifier = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma, degree=degree)
        self.fitted_classifier = None
        self.exp_path = exp_path

    def fit(self, entries: Entries):
        embeddings = []
        print("Extracting embeddings...")
        for entry in tqdm(entries):
            embedding = self.embedding.extract(entry["patch"]) #[B, D]
            context_embedding = self.embedding.extract(entry["context_patch"]) #[B, D]
            embedding = torch.cat([embedding, context_embedding], dim=1)
            embeddings.extend([embedding[i] for i in range(embedding.shape[0])])
        embeddings = torch.stack(embeddings)

        print("Fitting OCSVM...")
        model = self.classifier.fit(embeddings)
        print("Model fitted.")
        
        self.save_model(model)
        self.fitted_classifier = model
        return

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
        embedding = self.embedding.extract(entry["patch"]) #[B, D]
        context_embedding = self.embedding.extract(entry["context_patch"]) #[B, D]
        embedding = torch.cat([embedding, context_embedding], dim=1)
        if self.fitted_classifier is None:
            raise ValueError("Classifier not fitted yet")
        result = self.fitted_classifier.predict(embedding)
        result = torch.from_numpy(result) #type: ignore
        self.save_result(entry, result)
        return result

    def save_result(self, entry, result):
        fname = os.path.basename(entry["path"])
        fpath = os.path.join(self.exp_path, "result", f"{fname}.png")
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        fig = plot_patch_result(entry["img"], result, self.patch_size)
        fig.savefig(fpath)
        plt.close(fig)