from ultralytics import YOLO
import torch
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from glob import glob
from tqdm import tqdm

MODEL_PATH = "yolo26s.pt"
GOOD_DIR = "C:\\Users\\hiroh\\Downloads\\mvtec_anomaly_detection\\wood\\train\\good"
BAD_DIR = "C:\\Users\\hiroh\\Downloads\\mvtec_anomaly_detection\\wood\\test\\scratch"

def extract_features(model, entries):
    features = []
    for filename in tqdm(entries):
        img = Image.open(filename)
        img_np = np.array(img)
        # img_np = img_np.transpose(2, 0, 1)
        emb = model.embed(img_np)
        features.append(emb[0].numpy())
    return np.array(features)


if __name__ == "__main__":
    model = YOLO(MODEL_PATH)
    
    train_entries = glob(f"{GOOD_DIR}\\*.png")
    features = extract_features(model, train_entries)
    pca = PCA(n_components=7)
    result = pca.fit_transform(features)
    plt.scatter(result[:, 0], result[:, 1], alpha=0.5)
    
    test_entries = glob(f"{BAD_DIR}\\*.png")
    features_test = extract_features(model, test_entries)
    result_test = pca.transform(features_test)
    plt.scatter(result_test[:, 0], result_test[:, 1], color="red", alpha=0.5)
    
    plt.savefig("pca.png")
