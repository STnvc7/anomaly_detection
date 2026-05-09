import torch

def create_patch(img: torch.Tensor, patch_size: tuple[int, int]) -> torch.Tensor:
    """
    Args:
        img: (C, H, W)
        patch_size: (ph, pw) - パッチのピクセルサイズ
    """
    channels, c_h, c_w = img.shape
    ph, pw = patch_size

    assert c_h % ph == 0 and c_w % pw == 0, "Image size must be divisible by patch size"
    
    # 2. 縦・横方向に unfold
    # 形状の変化: (C, H, W) -> (C, num_h, W, ph) -> (C, num_h, num_w, ph, pw)
    patches = img.unfold(1, ph, ph).unfold(2, pw, pw)
    
    # 3. 次元の並べ替えと結合
    # (C, num_h, num_w, ph, pw) -> (num_h, num_w, C, ph, pw)
    patches = patches.permute(1, 2, 0, 3, 4).contiguous()
    
    # (N, C, ph, pw) に整形
    return patches.view(-1, channels, ph, pw)

def create_random_patch(img: torch.Tensor, patch_size: tuple[int, int], num_patches: int) -> torch.Tensor:
    height, width = patch_size
    # 1. 開始位置（左上座標）を一括で生成
    h_start = torch.randint(0, img.shape[1] - height + 1, (num_patches,))
    w_start = torch.randint(0, img.shape[2] - width + 1, (num_patches,))
    
    # 2. リスト内包表記で切り出してスタック
    patches = [img[:, h:h+height, w:w+width] for h, w in zip(h_start, w_start)]
    return torch.stack(patches)    