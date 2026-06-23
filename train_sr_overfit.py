"""
Overfitting sanity check for FlexVARSR.

Caches N images from the dataset once (fixing their crop and degradation),
then trains on those exact same samples for many iterations.  A working
training loop should drive the loss close to zero and push PSNR well above
30 dB.  Run this before committing to a full-scale training run.

Single-GPU only — no distributed training.
"""

import os
import math
import time
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.utils import save_image
from functools import partial

from dataset.nkusr8k import NKUSR8K

WANDB_KEY     = 'e32eed0c2509bf898b850b0065ab62345005fb73'
WANDB_ENTITY  = 'jinlovespho'
WANDB_PROJECT = 'iclr27_extreme_isr'

PATCH_NUMS = {
    256:  (1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
    512:  (1, 2, 3, 4, 6, 9, 13, 18, 24, 32),
    1024: (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64),
    1536: (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64, 96),
    2048: (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 21, 27, 36, 48, 64, 85, 128),
}
PATCH_SIZE = 16


# ─────────────────────────────────────────────────────────────────────────────
# Dataset: cache N samples once, repeat them to fill iters_per_ep
# ─────────────────────────────────────────────────────────────────────────────
class CachedOverfitDataset(Dataset):
    """
    Loads the first `n` samples from `base_dataset` at construction time,
    fixing their random crop and RealESRGAN degradation permanently.
    The dataset exposes `repeat` total index slots so the DataLoader
    produces enough batches for meaningful per-epoch metrics.
    """
    def __init__(self, base_dataset, n: int, repeat: int = 200):
        print(f'[overfit] caching {n} sample(s)...')
        self._cache  = [base_dataset[i] for i in range(min(n, len(base_dataset)))]
        self._repeat = repeat
        print(f'[overfit] cached {len(self._cache)} sample(s), '
              f'{repeat} steps per epoch')

    def __len__(self):
        return self._repeat

    def __getitem__(self, idx):
        return self._cache[idx % len(self._cache)]


# ─────────────────────────────────────────────────────────────────────────────
# Collate
# ─────────────────────────────────────────────────────────────────────────────
def sr_collate_fn(batch):
    lrs, hrs, scales = zip(*batch)
    hrs    = torch.stack(hrs)
    scales = torch.tensor(scales, dtype=torch.long)
    max_h  = max(t.shape[1] for t in lrs)
    max_w  = max(t.shape[2] for t in lrs)
    lrs_out = torch.stack([
        F.interpolate(t.unsqueeze(0), size=(max_h, max_w),
                      mode='bilinear', align_corners=False).squeeze(0)
        if (t.shape[1] != max_h or t.shape[2] != max_w) else t
        for t in lrs
    ])
    return lrs_out, hrs, scales


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser('FlexVARSR overfitting sanity check')

    p.add_argument('--data_path', default='/mnt/dataset1/VAR_VSR/dataset/image_data/NKUSR8K')
    p.add_argument('--vae_ckpt',  default='pretrained/FlexVAE.pth')
    p.add_argument('--var_ckpt',  default='pretrained/FlexVARd16-epo179.pth')
    p.add_argument('--out_dir',   default='result_train/FlexVARd16_SR_overfit')
    p.add_argument('--exp_name',  default='flexvard16_sr1024_overfit')

    p.add_argument('--hr_size',      type=int,   default=1024)
    p.add_argument('--sr_scales',    type=str,   default='4_8_16')
    p.add_argument('--depth',        type=int,   default=16)
    p.add_argument('--lr_cond_type', type=str,   default='vqvae',
                   choices=['vqvae', 'conv', 'prefix', 'scale'],
                   help='vqvae : pool VQ-VAE features → MLP → [B,C] (FlexVARSR); '
                        'conv  : ResNet CNN → global pool → [B,C] (FlexVARSRConv); '
                        'prefix: ControlNet CNN → spatial tokens prepended as prefix (FlexVARSRPrefix); '
                        'scale : CNN feature map interpolated per VAR scale as residuals (FlexVARSRScale)')

    p.add_argument('--overfit_n', type=int,   default=2,
                   help='number of images to memorise')
    p.add_argument('--bs',        type=int,   default=2)
    p.add_argument('--ep',        type=int,   default=100)
    p.add_argument('--iters_per_ep', type=int, default=200,
                   help='gradient steps per epoch (samples are repeated to fill this)')
    p.add_argument('--lr',        type=float, default=1e-4)
    p.add_argument('--wd',        type=float, default=0.05)
    p.add_argument('--grad_clip', type=float, default=2.0)
    p.add_argument('--fp16',      type=int,   default=2,  help='0=fp32 1=fp16 2=bf16')

    p.add_argument('--eval_every', type=int,  default=5)
    p.add_argument('--log_every',  type=int,  default=20)
    p.add_argument('--save_every', type=int,  default=50)
    p.add_argument('--seed',       type=int,  default=0)
    p.add_argument('--ts',         default=None, help='pre-generated timestamp (YYYYMMDD_HHMM) from the launch script')
    p.add_argument('--wandb',      action='store_true', default=False)

    args = p.parse_args()
    args.sr_scales  = tuple(int(s) for s in args.sr_scales.split('_'))
    args.patch_nums = PATCH_NUMS[args.hr_size]
    args.resos      = tuple(pn * PATCH_SIZE for pn in args.patch_nums)
    args.device     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return args


# ─────────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────────────────────────────────────
def compute_psnr(pred_01, gt_01):
    """pred_01, gt_01 in [0,1], shape [1,3,H,W]. Returns dB."""
    mse = ((pred_01 - gt_01) ** 2).mean()
    return (-10.0 * torch.log10(mse.clamp(min=1e-8))).item()


def _try_load_ssim():
    try:
        from torchmetrics.functional.image import structural_similarity_index_measure
        return structural_similarity_index_measure
    except ImportError:
        pass
    try:
        from torchmetrics.functional import ssim
        return ssim
    except ImportError:
        pass
    try:
        import numpy as np
        from skimage.metrics import structural_similarity as sk_ssim

        def _skimage_ssim(pred, gt, data_range=1.0):
            p = pred[0].permute(1, 2, 0).cpu().float().numpy()
            g = gt[0].permute(1, 2, 0).cpu().float().numpy()
            return torch.tensor(sk_ssim(p, g, data_range=data_range, channel_axis=2))

        return _skimage_ssim
    except ImportError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation: teacher-forced greedy decode → PSNR / SSIM / LPIPS + save imgs
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(ep, args, model, vae, trainer, loader, vis_dir, ssim_fn, lpips_fn, encode_lr):
    model.eval()
    Cvae     = vae.quantize.embedding.weight.shape[1]
    final_pn = args.patch_nums[-1]
    final_L  = final_pn * final_pn

    psnr_vals, ssim_vals, lpips_vals = [], [], []
    n_saved = 0

    for img_lq, img_gt, scales in loader:
        img_gt = img_gt.to(args.device)
        img_lq = img_lq.to(args.device)
        scales = scales.to(args.device)
        B      = img_gt.shape[0]

        quant_z, gt_BL = trainer.encode_hr_tokens(img_gt, args.patch_nums)
        lr_cond_BD     = encode_lr(img_lq)

        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(lr_cond_BD, quant_z.bfloat16(), args.patch_nums)

        pred_BL  = logits.float().argmax(dim=-1)
        final_BL = gt_BL.clone()
        for i, s in enumerate(scales.tolist()):
            boundary_pn = args.hr_size // s // PATCH_SIZE
            lr_n        = sum(1 for pn in args.patch_nums if pn <= boundary_pn)
            lr_tok_end  = trainer._token_cumsum[lr_n]
            final_BL[i, lr_tok_end:] = pred_BL[i, lr_tok_end:]

        finest_flat = final_BL[:, -final_L:].reshape(-1)
        quant_feat  = vae.quantize.get_codebook_entry(
            finest_flat, shape=(B, Cvae, final_pn, final_pn)
        )
        pred_imgs = vae.decode_tiled(quant_feat).clamp(-1, 1).float()

        sr_01 = (pred_imgs + 1) / 2
        gt_01 = (img_gt    + 1) / 2
        lq_up = F.interpolate(img_lq, size=(args.hr_size, args.hr_size),
                               mode='bilinear', align_corners=False).clamp(0, 1)

        for i in range(B):
            sr_i = sr_01[i:i+1]
            gt_i = gt_01[i:i+1]

            psnr_vals.append(compute_psnr(sr_i, gt_i))

            if ssim_fn is not None:
                try:
                    ssim_vals.append(ssim_fn(sr_i, gt_i, data_range=1.0).item())
                except Exception:
                    ssim_vals.append(float('nan'))
            else:
                ssim_vals.append(float('nan'))

            if lpips_fn is not None:
                lpips_vals.append(lpips_fn(sr_i * 2 - 1, gt_i * 2 - 1).mean().item())
            else:
                lpips_vals.append(float('nan'))

            # save LR | Restored | GT concatenated horizontally
            s = scales[i].item()
            concat = torch.cat([lq_up[i], sr_01[i], gt_01[i]], dim=2)  # [3, H, W*3]
            save_image(concat, os.path.join(vis_dir, f'ep{ep:04d}_{n_saved:02d}_scale{s}x_LR-SR-GT.png'))
            n_saved += 1

    avg_psnr  = sum(psnr_vals)  / len(psnr_vals)
    avg_ssim  = sum(ssim_vals)  / len(ssim_vals)
    avg_lpips = sum(lpips_vals) / len(lpips_vals)

    print(f'  [eval ep{ep:04d}]  PSNR: {avg_psnr:.3f} dB  '
          f'SSIM: {avg_ssim:.4f}  LPIPS: {avg_lpips:.4f}')

    model.train()
    return avg_psnr, avg_ssim, avg_lpips


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = get_args()
    import random as _random
    import numpy as _np
    _random.seed(args.seed)
    _np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    import datetime
    ts = args.ts or datetime.datetime.now().strftime('%Y%m%d_%H%M')
    run_dir = os.path.join(args.out_dir, f'{ts}_{args.exp_name}')
    vis_dir = os.path.join(run_dir, 'val_vis')
    os.makedirs(vis_dir, exist_ok=True)
    print(f'[overfit] run dir: {run_dir}')

    # ── wandb ────────────────────────────────────────────────────────────────
    if args.wandb:
        import wandb
        wandb.login(key=WANDB_KEY)
        wandb.init(project=WANDB_PROJECT, entity=WANDB_ENTITY,
                   name=f'{ts}_{args.exp_name}', config=vars(args),
                   dir=run_dir)

    # ── dataset ──────────────────────────────────────────────────────────────
    base_ds = NKUSR8K(data_root=args.data_path, hr_size=args.hr_size,
                      scales=args.sr_scales, split='train', device='cpu')
    ds = CachedOverfitDataset(base_ds, n=args.overfit_n, repeat=args.iters_per_ep * args.bs)
    loader = DataLoader(ds, batch_size=args.bs, shuffle=True,
                        num_workers=0, collate_fn=sr_collate_fn)
    # eval uses the exact same cached samples as training (share the cache, not a new dataset)
    class _EvalDataset(torch.utils.data.Dataset):
        def __init__(self, cache): self._cache = cache
        def __len__(self): return len(self._cache)
        def __getitem__(self, idx): return self._cache[idx]
    eval_loader = DataLoader(
        _EvalDataset(ds._cache),
        batch_size=args.overfit_n, shuffle=False,
        num_workers=0, collate_fn=sr_collate_fn,
    )

    # ── models ───────────────────────────────────────────────────────────────
    from models import build_vae_var

    vae, _ = build_vae_var(
        V=8912, Cvae=32,
        device=args.device,
        patch_nums=args.patch_nums,
        num_classes=1000,
        depth=args.depth,
        flash_if_available=True, fused_if_available=True,
        vae_ckpt=args.vae_ckpt,
    )
    vae.requires_grad_(False).eval()

    if args.lr_cond_type == 'conv':
        from models.flexvar_sr_conv import build_flexvar_sr_conv
        model = build_flexvar_sr_conv(
            vae_local=vae, depth=args.depth, hr_size=args.hr_size,
            pretrained_path=args.var_ckpt, device=args.device,
        )
        encode_lr = model.encode_lr_condition          # (img_lq,) → [B, C]

    elif args.lr_cond_type == 'prefix':
        from models.flexvar_sr_prefix import build_flexvar_sr_prefix
        model = build_flexvar_sr_prefix(
            vae_local=vae, depth=args.depth, hr_size=args.hr_size,
            pretrained_path=args.var_ckpt, device=args.device,
        )
        encode_lr = model.encode_lr_condition          # (img_lq,) → [B, L_prefix, C]

    elif args.lr_cond_type == 'scale':
        from models.flexvar_sr_scale import build_flexvar_sr_scale
        model = build_flexvar_sr_scale(
            vae_local=vae, depth=args.depth, hr_size=args.hr_size,
            pretrained_path=args.var_ckpt, device=args.device,
        )
        encode_lr = model.encode_lr_condition          # (img_lq,) → [B, C, h/16, w/16]

    else:  # vqvae
        from models.flexvar_sr import build_flexvar_sr
        model = build_flexvar_sr(
            vae_local=vae, depth=args.depth, hr_size=args.hr_size,
            pretrained_path=args.var_ckpt, device=args.device,
        )
        encode_lr = lambda img_lq: model.encode_lr_condition(vae, img_lq)  # → [B, C]

    # ── optimizer ────────────────────────────────────────────────────────────
    from utils.lr_control import filter_params
    from utils.amp_sc import AmpOptimizer

    names, paras, para_groups = filter_params(model, nowd_keys={
        'cls_token', 'start_token', 'task_token', 'cfg_uncond',
        'pos_embed', 'pos_1LC', 'pos_start', 'start_pos', 'lvl_embed',
        'gamma', 'beta', 'ada_gss', 'scale_mul', 'null_cond',
    })
    
    optimizer = AmpOptimizer(
        mixed_precision=args.fp16,
        optimizer=partial(torch.optim.AdamW, betas=(0.9, 0.95))(
            params=para_groups, lr=args.lr, weight_decay=0),
        names=names, paras=paras,
        grad_clip=args.grad_clip, n_gradient_accumulation=1,
    )
    del names, paras, para_groups

    # ── trainer (reuse SRTrainer for encode/loss helpers) ────────────────────
    from trainer_sr import SRTrainer

    class _NullDDP(nn.Module):
        def __init__(self, m): super().__init__(); self.module = m
        def forward(self, *a, **kw): return self.module(*a, **kw)
        require_backward_grad_sync = False

    trainer = SRTrainer(
        device=args.device, patch_nums=args.patch_nums, resos=args.resos,
        hr_size=args.hr_size, vae_local=vae,
        var_wo_ddp=model, var=_NullDDP(model), var_opt=optimizer,
    )

    # ── metric helpers ───────────────────────────────────────────────────────
    ssim_fn  = _try_load_ssim()
    lpips_fn = None
    try:
        import lpips as _lp
        lpips_fn = _lp.LPIPS(net='alex').to(args.device).eval()
    except Exception:
        print('[overfit] lpips unavailable — LPIPS will be NaN')

    ce_loss = nn.CrossEntropyLoss(reduction='none')

    # ── training loop ────────────────────────────────────────────────────────
    g_step   = 0
    V        = vae.vocab_size
    start_t  = time.time()

    # baseline evaluation before any gradient update
    print('[overfit] evaluating before training (ep 0) ...')
    psnr, ssim, lpips_val = evaluate(
        0, args, model, vae, trainer, eval_loader, vis_dir, ssim_fn, lpips_fn, encode_lr,
    )
    if args.wandb:
        import wandb
        wandb.log({'val/psnr': psnr, 'val/ssim': ssim, 'val/lpips': lpips_val}, step=0)

    for ep in range(1, args.ep + 1):
        model.train()
        ep_losses = []

        for it, (img_lq, img_gt, scales) in enumerate(loader):
            
            img_gt = img_gt.to(args.device)
            img_lq = img_lq.to(args.device)
            scales = scales.to(args.device)
            B      = img_gt.shape[0]
            
            # save_image(img_lq, 'img_lq.jpg', normalize=True)
            # save_image(img_gt, 'img_hq.jpg', normalize=True)
            
            quant_z, gt_BL = trainer.encode_hr_tokens(img_gt, args.patch_nums)
            lr_cond_BD     = encode_lr(img_lq)

            with optimizer.amp_ctx:
                logits = model(lr_cond_BD, quant_z, args.patch_nums)
                loss_per_tok = ce_loss(logits.view(-1, V), gt_BL.view(-1)).view(B, -1)
                loss_mask    = trainer._hr_loss_mask(scales)
                loss         = (loss_per_tok * loss_mask).sum(dim=-1).mean()

            grad_norm, _ = optimizer.backward_clip_step(loss=loss, stepping=True)
            ep_losses.append(loss.item())
            g_step += 1

            if it % args.log_every == 0:
                gn = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else (grad_norm or 0.)
                print(f'  ep {ep:04d}/{args.ep}  it {it:04d}/{len(loader)}  '
                      f'loss: {loss.item():.4f}  grad_norm: {gn:.3f}')
                if args.wandb:
                    import wandb
                    wandb.log({'train/loss': loss.item(), 'train/grad_norm': gn,
                               'train/lr': args.lr}, step=g_step)

        avg_loss = sum(ep_losses) / len(ep_losses)
        elapsed  = (time.time() - start_t) / 60
        print(f'[ep {ep:04d}/{args.ep}]  avg_loss: {avg_loss:.4f}  '
              f'elapsed: {elapsed:.1f} min')

        if args.wandb:
            import wandb
            wandb.log({'epoch/loss_mean': avg_loss}, step=g_step)

        # evaluation
        if ep % args.eval_every == 0 or ep == args.ep:
            psnr, ssim, lpips_val = evaluate(
                ep, args, model, vae, trainer, eval_loader,
                vis_dir, ssim_fn, lpips_fn, encode_lr,
            )
            if args.wandb:
                import wandb
                wandb.log({'val/psnr': psnr, 'val/ssim': ssim,
                           'val/lpips': lpips_val}, step=g_step)

        if ep % args.save_every == 0:
            ckpt_path = os.path.join(run_dir, f'overfit_ep{ep:04d}.pth')
            torch.save({'epoch': ep, 'model': model.state_dict()}, ckpt_path)
            print(f'[ckpt]  epoch {ep} → {ckpt_path}')

    # ── save final model ─────────────────────────────────────────────────────
    ckpt_path = os.path.join(run_dir, 'overfit_final.pth')
    torch.save({'epoch': args.ep, 'model': model.state_dict()}, ckpt_path)
    print(f'\n[done]  checkpoint → {ckpt_path}')

    if args.wandb:
        import wandb
        wandb.finish()


if __name__ == '__main__':
    main()
