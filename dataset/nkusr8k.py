import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from dataset.degradation import RealESRGAN_degradation

_DEFAULT_DATA_ROOT = '/mnt/dataset1/VAR_VSR/dataset/image_data/NKUSR8K'
_DEFAULT_OPT = os.path.join(os.path.dirname(__file__), 'degradation', 'params_realesrgan.yml')


class NKUSR8K(Dataset):
    """
    NKUSR8K dataset with on-the-fly RealESRGAN degradation.

    A scale factor is sampled uniformly from `scales` each call, giving
    LR resolutions of hr_size // scale (e.g. 2048//4=512, //8=256, //16=128).

    Returns (img_lq, img_gt, scale):
        img_lq : [3, hr_size // scale, hr_size // scale]  float32 in [0, 1]
        img_gt : [3, hr_size, hr_size]                     float32 in [-1, 1]
        scale  : int  —  the SR scale factor used (4, 8, or 16)
    """

    def __init__(
        self,
        data_root: str = _DEFAULT_DATA_ROOT,
        hr_size: int = 2048,
        scales: tuple = (4, 8, 16),
        split: str = 'train',
        val_ratio: float = 0.02,
        device: str = 'cpu',
        opt_path: str = _DEFAULT_OPT,
    ):
        self.hr_size = hr_size
        self.scales = scales

        exts = ('*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG')
        all_paths = []
        for ext in exts:
            all_paths += glob.glob(os.path.join(data_root, ext))
        all_paths = sorted(all_paths)
        assert len(all_paths) > 0, f'No images found under {data_root}'

        n_val = max(1, int(len(all_paths) * val_ratio))
        if split == 'val':
            self.image_paths = all_paths[:n_val]
        else:
            self.image_paths = all_paths[n_val:]

        self.degradation = RealESRGAN_degradation(opt_path=opt_path, device=device)
        self.hr_norm = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

        print(f'NKUSR8K [{split}]: {len(self.image_paths)} images, HR={hr_size}, scales={scales}')

    def __len__(self):
        return len(self.image_paths)

    def _random_crop(self, img: np.ndarray, size: int) -> np.ndarray:
        h, w = img.shape[:2]
        if h < size or w < size:
            factor = size / min(h, w) + 1e-6
            new_h, new_w = max(size, int(h * factor)), max(size, int(w * factor))
            img = np.array(Image.fromarray(img).resize((new_w, new_h), Image.LANCZOS))
            h, w = img.shape[:2]
        top = random.randint(0, h - size)
        left = random.randint(0, w - size)
        return img[top: top + size, left: left + size]

    def __getitem__(self, index):
        scale = random.choice(self.scales)

        img_path = self.image_paths[index]
        img = Image.open(img_path).convert('RGB')
        img = np.array(img, dtype=np.float32) / 255.0  # HWC, [0, 1]

        img = self._random_crop(img, self.hr_size)  # (hr_size, hr_size, 3)

        # degrade_process: numpy HWC [0,1] → (img_gt, img_lq) both [1, C, H, W] in [0, 1]
        img_gt, img_lq = self.degradation.degrade_process(img, scale_final=scale)

        img_gt = img_gt.squeeze(0)  # [3, hr_size, hr_size]
        img_lq = img_lq.squeeze(0)  # [3, hr_size // scale, hr_size // scale]

        img_gt = self.hr_norm(img_gt)  # normalize to [-1, 1] for VAR

        return img_lq, img_gt, scale


def build_nkusr8k(args, device='cpu'):
    return NKUSR8K(
        data_root=getattr(args, 'data_path', _DEFAULT_DATA_ROOT),
        hr_size=getattr(args, 'data_load_reso', 256),
        split=getattr(args, 'split', 'train'),
        device=device,
    )


if __name__ == '__main__':
    import torch.nn.functional as F
    from torchvision.utils import save_image

    target_hr_res = 2048
    ds = NKUSR8K(hr_size=target_hr_res, scales=(4, 8, 16), split='train')
    
    count=0
    for idx, (lr, hr, scale) in enumerate(ds):
        
        lr_h, lr_w = lr.shape[-2:]
        hr_h, hr_w = hr.shape[-2:]
        
        img_save_dir = os.path.join('vis', f'target_hr_res{target_hr_res}')
        os.makedirs(img_save_dir, exist_ok=True)
        save_image(lr, f'{img_save_dir}/img{idx}_lr_{lr_h}_{lr_w}_scale{scale}.jpg', normalize=True)
        save_image(hr, f'{img_save_dir}/img{idx}_hr_{hr_h}_{hr_w}.jpg', normalize=True)
        
        count+=1 
        if count == 10:
            break
        
        
    breakpoint()
