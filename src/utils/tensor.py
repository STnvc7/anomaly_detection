import torch
import torch.nn.functional as F

def create_patch(img: torch.Tensor, patch_size: tuple[int, int]) -> torch.Tensor:
    """
    Args:
        img: (C, H, W)
        patch_size: (ph, pw) - パッチのピクセルサイズ
    """
    channels, c_h, c_w = img.shape
    ph, pw = patch_size

    assert c_h % ph == 0 and c_w % pw == 0, "Image size must be divisible by patch size"
    
    patches = img.unfold(1, ph, ph).unfold(2, pw, pw)
    patches = patches.permute(1, 2, 0, 3, 4).contiguous()
    return patches.view(-1, channels, ph, pw)

def create_context_patch(img: torch.Tensor, patch_size: tuple[int, int], context_size: tuple[int, int]) -> torch.Tensor:
    channels, c_h, c_w = img.shape
    ph, pw = patch_size
    ch, cw = context_size

    pad_h = (ch - ph) // 2
    pad_w = (cw - pw) // 2
    
    img_padded = F.pad(img, (pad_w, pad_w, pad_h, pad_h), mode='reflect')
    
    patches = img_padded.unfold(1, ch, ph).unfold(2, cw, pw)
    patches = patches.permute(1, 2, 0, 3, 4).contiguous()
    return patches.view(-1, channels, ch, cw)

def create_random_patch(img: torch.Tensor, patch_size: tuple[int, int], num_patches: int) -> torch.Tensor:
    height, width = patch_size
    # 1. 開始位置（左上座標）を一括で生成
    h_start = torch.randint(0, img.shape[1] - height + 1, (num_patches,))
    w_start = torch.randint(0, img.shape[2] - width + 1, (num_patches,))
    
    # 2. リスト内包表記で切り出してスタック
    patches = [img[:, h:h+height, w:w+width] for h, w in zip(h_start, w_start)]
    return torch.stack(patches)    