import torch
import timm
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from glob import glob
from tqdm import tqdm

MODEL_PATH = "yolo26s-seg.pt"
GOOD_DIR = "C:\\Users\\hiroh\\Downloads\\mvtec_anomaly_detection\\wood\\train\\good"
BAD_DIR = "C:\\Users\\hiroh\\work\\anomaly_detection\\bin\\patch"

def create_patch(img, n_rows, n_cols):
    rows, cols, _ = img.shape
    patch_rows = rows // n_rows
    patch_cols = cols // n_cols
    patches = []
    for i in range(n_rows):
        for j in range(n_cols):
            patch = img[i*patch_rows:(i+1)*patch_rows, j*patch_cols:(j+1)*patch_cols]
            patches.append(patch)
    return np.array(patches)

def extract_train_features(model, transform, entries):
    features = []
    for filename in tqdm(entries):
        img = Image.open(filename)
        img_np = np.array(img)
        patches = create_patch(img_np, 4, 4)
        patches = patches.transpose(0, 3, 1, 2)
        patches = torch.from_numpy(patches).float() / 255.0
        with torch.no_grad():
            # emb = model(transform(patches))
            output = model.forward_features(transform(patches))
            emb = model.forward_head(output, pre_logits=True)
        features.extend(emb.numpy())
    return np.array(features)
    
def extract_test_features(model, transform, entries):
    features = []
    for filename in tqdm(entries):
        img = Image.open(filename)
        img_np = np.array(img)
        img_np = img_np.transpose(2,0,1)
        img = torch.from_numpy(img_np).float() / 255.0
        with torch.no_grad():
            # emb = model(transform(img).unsqueeze(0))
            output = model.forward_features(transform(img).unsqueeze(0))
            emb = model.forward_head(output, pre_logits=True)
        features.append(emb[0].numpy())
    return np.array(features)


if __name__ == "__main__":
    model = timm.create_model(
        'convnextv2_atto.fcmae',
        pretrained=True,
        num_classes=0,  # remove classifier nn.Linear
    )
    model = model.eval()
    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)
    
    train_entries = glob(f"{GOOD_DIR}\\*.png")
    features = extract_train_features(model, transform, train_entries)
    pca = PCA(n_components=7)
    result = pca.fit_transform(features)
    plt.scatter(result[:, 0], result[:, 1], c="blue", alpha=0.5)
    
    test_entries = glob(f"{BAD_DIR}\\*.png")
    features_test = extract_test_features(model, transform, test_entries)
    result_test = pca.transform(features_test)
    plt.scatter(result_test[:, 0], result_test[:, 1], color="red", alpha=0.5)
    
    plt.savefig("pca_patch_convnext.png")
