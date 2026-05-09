from sklearn.ensemble import IsolationForest
import torch
import os
import joblib
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils.plot import plot_patch_result
from interface.embedding import ImageEmbedding
from interface.classifier import Classifier

class IsolationForestClassifier(Classifier):
    def __init__(
        self, 
        embedding: ImageEmbedding,
        patch_size: tuple[int, int],
        n_estimators: int,
        max_samples: str,
        contamination: str,
        random_state: int | None,
        exp_path: str,
    ):
        self.embedding = embedding
        self.patch_size = patch_size
        # IsolationForestの初期化
        self.classifier = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1 # 並列処理を有効化
        )
        self.fitted_classifier = None
        self.exp_path = exp_path

    def fit(self, entries):
        embeddings = []
        print("Extracting embeddings for Isolation Forest...")
        for entry in tqdm(entries):
            embedding = self.embedding.extract(entry["patch"]) #[B, D]
            embeddings.extend([embedding[i] for i in range(embedding.shape[0])])
        
        # CPU上のnumpy配列として渡す必要があるため変換
        embeddings = torch.stack(embeddings).cpu().numpy()

        print("Fitting Isolation Forest...")
        model = self.classifier.fit(embeddings)
        print("Model fitted.")
        
        self.save_model(model)
        self.fitted_classifier = model
        return

    def save_model(self, model):
        fpath = os.path.join(self.exp_path, "model", "if_model.pkl")
        os.makedirs(os.path.dirname(fpath), exist_ok=True)
        joblib.dump(model, fpath)
        return

    def load_model(self):
        fpath = os.path.join(self.exp_path, "model", "if_model.pkl")
        if not os.path.exists(fpath):
            raise ValueError(f"Model not found at {fpath}")
        self.fitted_classifier = joblib.load(fpath)
        return

    def predict(self, entries):
        print("Predicting with Isolation Forest...")
        for entry in tqdm(entries):
            self.predict_step(entry)
        return

    def predict_step(self, entry):
        embedding = self.embedding.extract(entry["patch"]).cpu().numpy()
        if self.fitted_classifier is None:
            raise ValueError("Classifier not fitted yet")
        
        # Isolation Forestのpredictも OCSVM 同様、正常: 1, 異常: -1 を返します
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