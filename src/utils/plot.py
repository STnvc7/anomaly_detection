import matplotlib.pyplot as plt
import matplotlib.patches as patches_lib # 変数名の衝突を避けるため別名でインポート
import torch

def plot_patch_result(img: torch.Tensor, result: torch.Tensor, patch_size: tuple[int, int]):
    """
    Args:
        img: (C, H, W) テンソル
        result: (N,) 推論結果のラベル（-1が異常など）
        patch_size: (ph, pw) パッチのピクセルサイズ
    """
    channels, h, w = img.shape
    ph, pw = patch_size
    
    # 1. 横方向と縦方向にいくつのパッチが並んでいるかを計算
    num_w = w // pw
    num_h = h // ph
    
    fig, ax = plt.subplots(1, figsize=(8, 8))
    
    # 表示用に (C, H, W) -> (H, W, C) に変換
    display_img = img.permute(1, 2, 0).cpu().numpy()
    ax.imshow(display_img)
    
    for idx, label in enumerate(result):
        if label == -1:
            # 2. インデックスからグリッド上の位置（行・列）を特定
            # resultは(N,)で、create_patchにて (num_h * num_w) の順に並んでいる
            row = idx // num_w
            col = idx % num_w
            
            # 3. ピクセル座標に変換
            y = row * ph
            x = col * pw
            
            # 4. 矩形を描画
            # patches.Rectangle は matplotlib.patches を指す必要がある
            rect = patches_lib.Rectangle(
                (x, y), pw, ph, 
                linewidth=2, edgecolor='red', facecolor='red', alpha=0.3
            )
            ax.add_patch(rect)
            
    plt.axis('off')
    plt.tight_layout()
    return fig