"""
Super-resolution fine-tuning script for FlexVAR.

Usage (single node, auto-detect GPUs):
    bash scripts/train_sr.sh

What this script does:
  1. Loads the frozen VQ-VAE (FlexVAE.pth).
  2. Builds FlexVARSR from a pretrained FlexVAR checkpoint.
  3. Fine-tunes on NKUSR8K with RealESRGAN degradation at 2048px HR,
     supporting 4×/8×/16× LR inputs in the same batch.
  4. Loss is restricted to HR-only token scales (LR-prefix tokens are masked).
"""

import gc
import os
import sys
import time
import warnings
import argparse
from functools import partial

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP

import dist
from utils import misc
from utils.data_sampler import DistInfiniteBatchSampler
from utils.misc import auto_resume
from utils.amp_sc import AmpOptimizer
from utils.lr_control import filter_params
from dataset.nkusr8k import NKUSR8K

WANDB_KEY    = 'e32eed0c2509bf898b850b0065ab62345005fb73'
WANDB_ENTITY = 'jinlovespho'
WANDB_PROJECT = 'iclr27_extreme_isr'

# patch_nums for each HR target resolution  (patch_size = 16)
PATCH_NUMS = {
    256:  (1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
    512:  (1, 2, 3, 4, 6, 9, 13, 18, 24, 32),
    1024: (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64),
    2048: (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 21, 27, 36, 48, 64, 85, 128),
}
PATCH_SIZE = 16


# ─────────────────────────────────────────────────────────────────────────────
# Collate: variable LR sizes → resize all to the largest LR in the batch
# (bilinear resize instead of zero-pad avoids corrupting the condition encoder)
# ─────────────────────────────────────────────────────────────────────────────
def sr_collate_fn(batch):
    """batch: list of (img_lq [3,h,w], img_gt [3,H,W], scale:int)"""
    lrs, hrs, scales = zip(*batch)
    hrs    = torch.stack(hrs, dim=0)
    scales = torch.tensor(scales, dtype=torch.long)

    max_h = max(t.shape[1] for t in lrs)
    max_w = max(t.shape[2] for t in lrs)
    lrs_out = torch.stack([
        F.interpolate(t.unsqueeze(0), size=(max_h, max_w),
                      mode='bilinear', align_corners=False).squeeze(0)
        if (t.shape[1] != max_h or t.shape[2] != max_w) else t
        for t in lrs
    ], dim=0)
    return lrs_out, hrs, scales


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser('FlexVAR super-resolution fine-tuning')

    # paths
    p.add_argument('--data_path', default='/mnt/dataset1/VAR_VSR/dataset/image_data/NKUSR8K')
    p.add_argument('--vae_ckpt',  default='pretrained/FlexVAE.pth')
    p.add_argument('--var_ckpt',  default='pretrained/FlexVARd16-epo179.pth',
                   help='pretrained FlexVAR checkpoint to initialise FlexVARSR')
    p.add_argument('--out_dir',   default='out_sr')
    p.add_argument('--exp_name',  default='flexvar_sr')

    # SR dataset
    p.add_argument('--hr_size',   type=int, default=2048)
    p.add_argument('--sr_scales', type=str, default='4_8_16',
                   help='underscore-separated SR scale factors, e.g. 4_8_16')

    # model
    p.add_argument('--depth',     type=int, default=16,
                   help='FlexVAR depth (16 / 20 / 24); must match --var_ckpt')

    # optimisation
    p.add_argument('--bs',        type=int,   default=32,   help='global batch size')
    p.add_argument('--ep',        type=int,   default=50,   help='total epochs')
    p.add_argument('--lr',        type=float, default=1e-4)
    p.add_argument('--wd',        type=float, default=0.05)
    p.add_argument('--grad_clip', type=float, default=2.0)
    p.add_argument('--fp16',      type=int,   default=2,    help='0=fp32 1=fp16 2=bf16')
    p.add_argument('--ac',        type=int,   default=1,    help='gradient accumulation steps')

    # logging
    p.add_argument('--wandb',       action='store_true', default=False,
                   help='enable Weights & Biases logging (master process only)')
    p.add_argument('--eval_every',  type=int, default=1,
                   help='run SR visualisation on val set every N epochs')
    p.add_argument('--n_vis',       type=int, default=4,
                   help='number of val samples to visualise per eval')

    # misc
    p.add_argument('--workers',    type=int, default=4)
    p.add_argument('--save_every', type=int, default=5,  help='save checkpoint every N epochs')
    p.add_argument('--seed',       type=int, default=0)
    p.add_argument('--log_every',  type=int, default=50)
    p.add_argument('--ts',         default=None, help='pre-generated timestamp (YYYYMMDD_HHMMss) from the launch script')

    args = p.parse_args()

    # derived
    args.sr_scales  = tuple(int(s) for s in args.sr_scales.split('_'))
    args.patch_nums = PATCH_NUMS[args.hr_size]
    args.resos      = tuple(pn * PATCH_SIZE for pn in args.patch_nums)

    world_size       = dist.get_world_size()
    args.batch_size  = max(1, args.bs // world_size // args.ac)
    args.glb_batch_size = args.batch_size * world_size * args.ac
    args.tlr         = args.lr * args.glb_batch_size / 256
    args.device      = dist.get_device()

    return args


# ─────────────────────────────────────────────────────────────────────────────
# Build everything
# ─────────────────────────────────────────────────────────────────────────────
def build_everything(args):
    auto_resume_info, start_ep, start_it, trainer_state, _ = auto_resume(args, 'sr-ckpt*.pth')

    # tensorboard
    tb_lg: misc.TensorboardLogger
    if dist.is_master():
        os.makedirs(args.tb_log_dir_path, exist_ok=True)
        tb_lg = misc.DistLogger(
            misc.TensorboardLogger(log_dir=args.tb_log_dir_path,
                                   filename_suffix=f'__{misc.time_str("%m%d_%H%M")}'),
            verbose=True)
        tb_lg.flush()
    else:
        tb_lg = misc.DistLogger(None, verbose=False)
    dist.barrier()

    # ── dataset ──────────────────────────────────────────────────────────────
    dataset_train = NKUSR8K(
        data_root=args.data_path,
        hr_size=args.hr_size,
        scales=args.sr_scales,
        split='train',
        device='cpu',
    )
    dataset_val = NKUSR8K(
        data_root=args.data_path,
        hr_size=args.hr_size,
        scales=args.sr_scales,
        split='val',
        device='cpu',
    )

    ld_train = DataLoader(
        dataset=dataset_train,
        num_workers=args.workers,
        pin_memory=True,
        batch_sampler=DistInfiniteBatchSampler(
            dataset_len=len(dataset_train),
            glb_batch_size=args.glb_batch_size,
            same_seed_for_all_ranks=0,
            shuffle=True, fill_last=True,
            rank=dist.get_rank(), world_size=dist.get_world_size(),
            start_ep=start_ep, start_it=start_it,
        ),
        collate_fn=sr_collate_fn,
    )
    iters_train = len(ld_train)
    ld_train    = iter(ld_train)

    ld_val = DataLoader(
        dataset=dataset_val,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        collate_fn=sr_collate_fn,
    )

    # ── models ───────────────────────────────────────────────────────────────
    from models import build_vae_var
    from models.flexvar_sr import build_flexvar_sr

    # frozen VQ-VAE (weights come from vae_ckpt only)
    vae_local, _ = build_vae_var(
        V=8912, Cvae=32,
        device=args.device,
        patch_nums=args.patch_nums,
        num_classes=1000,
        depth=args.depth,
        flash_if_available=True, fused_if_available=True,
        vae_ckpt=args.vae_ckpt,
    )
    vae_local.requires_grad_(False)
    vae_local.eval()

    # FlexVARSR – backbone loaded from pretrained FlexVAR checkpoint
    var_wo_ddp = build_flexvar_sr(
        vae_local=vae_local,
        depth=args.depth,
        hr_size=args.hr_size,
        pretrained_path=args.var_ckpt,
        device=args.device,
    )

    var: DDP = (DDP if dist.initialized() else NullDDP)(
        var_wo_ddp,
        device_ids=[dist.get_local_rank()],
        find_unused_parameters=False,
        broadcast_buffers=False,
    )

    # ── optimizer ────────────────────────────────────────────────────────────
    # positional / normalisation params are excluded from weight decay
    names, paras, para_groups = filter_params(var_wo_ddp, nowd_keys={
        'cls_token', 'start_token', 'task_token', 'cfg_uncond',
        'pos_embed', 'pos_1LC', 'pos_start', 'start_pos', 'lvl_embed',
        'gamma', 'beta', 'ada_gss', 'scale_mul',
        'null_cond',     # new SR param – no wd
    })
    opt_clz  = partial(torch.optim.AdamW, betas=(0.9, 0.95))
    var_optim = AmpOptimizer(
        mixed_precision=args.fp16,
        optimizer=opt_clz(params=para_groups, lr=args.tlr, weight_decay=0),
        names=names, paras=paras,
        grad_clip=args.grad_clip, n_gradient_accumulation=args.ac,
    )
    del names, paras, para_groups

    # ── SR trainer ───────────────────────────────────────────────────────────
    from trainer_sr import SRTrainer
    trainer = SRTrainer(
        device=args.device,
        patch_nums=args.patch_nums,
        resos=args.resos,
        hr_size=args.hr_size,
        vae_local=vae_local,
        var_wo_ddp=var_wo_ddp,
        var=var,
        var_opt=var_optim,
        label_smooth=0.0,
    )
    if trainer_state is not None and len(trainer_state):
        trainer.load_state_dict(trainer_state, strict=False, skip_vae=True)
    del vae_local, var_wo_ddp, var, var_optim

    dist.barrier()
    return tb_lg, trainer, start_ep, start_it, iters_train, ld_train, ld_val


# ─────────────────────────────────────────────────────────────────────────────
# One epoch
# ─────────────────────────────────────────────────────────────────────────────
def train_one_ep(ep, is_first_ep, start_it, args, tb_lg, ld_or_itrt, iters_train, trainer):
    from trainer_sr import SRTrainer
    from utils.lr_control import lr_wd_annealing
    trainer: SRTrainer

    me = misc.MetricLogger(delimiter='  ')
    me.add_meter('tlr', misc.SmoothedValue(window_size=1, fmt='{value:.2g}'))
    me.add_meter('tnm', misc.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    [me.add_meter(x, misc.SmoothedValue(fmt='{median:.3f} ({global_avg:.3f})'))
     for x in ['Lm', 'Lt']]
    [me.add_meter(x, misc.SmoothedValue(fmt='{median:.2f} ({global_avg:.2f})'))
     for x in ['Accm', 'Acct']]
    header = f'[Ep]: [{ep:4d}/{args.ep}]'

    if is_first_ep:
        warnings.filterwarnings('ignore', category=DeprecationWarning)
        warnings.filterwarnings('ignore', category=UserWarning)

    g_it     = ep * iters_train
    max_it   = args.ep * iters_train
    wp_it    = args.wp * iters_train

    for it, (img_lq, img_gt, scales) in me.log_every(
            start_it, iters_train, ld_or_itrt, args.log_every, header):
        g_it = ep * iters_train + it
        if it < start_it:
            continue
        if is_first_ep and it == start_it:
            warnings.resetwarnings()

        img_gt = img_gt.to(args.device, non_blocking=True)   # [B, 3, H, W]  in [-1, 1]
        img_lq = img_lq.to(args.device, non_blocking=True)   # [B, 3, h, w]  in [ 0,  1]
        scales = scales.to(args.device, non_blocking=True)   # [B]

        min_tlr, max_tlr, min_twd, max_twd = lr_wd_annealing(
            'lin0', trainer.var_opt.optimizer,
            args.tlr, args.wd, args.wd,
            g_it, wp_it, max_it,
        )
        args.cur_lr, args.cur_wd = max_tlr, max_twd
        stepping = (g_it + 1) % args.ac == 0

        grad_norm, scale_log2 = trainer.train_step(
            it=it, g_it=g_it, stepping=stepping,
            metric_lg=me, tb_lg=tb_lg,
            img_gt=img_gt, img_lq=img_lq, scales=scales,
        )

        me.update(tlr=max_tlr)
        tb_lg.set_step(step=g_it)
        tb_lg.update(head='SR_opt_lr/lr_max',    sche_tlr=max_tlr)
        tb_lg.update(head='SR_opt_grad/fp16',    scale_log2=scale_log2)
        if args.grad_clip > 0:
            tb_lg.update(head='SR_opt_grad/grad', grad_norm=grad_norm)

        # wandb per-iteration log (same cadence as metric_lg)
        if args.wandb and dist.is_master() and (it == 0 or it % args.log_every == 0):
            import wandb
            wlog = {'train/lr': max_tlr}
            if grad_norm is not None:
                wlog['train/grad_norm'] = float(grad_norm)
            if scale_log2 is not None:
                wlog['train/amp_scale_log2'] = scale_log2
            _key_map = {
                'Lm':   'train/loss_mean_all_scales',
                'Lt':   'train/loss_finest_scale',
                'Accm': 'train/token_acc_mean_all_scales',
                'Acct': 'train/token_acc_finest_scale',
            }
            for k, wk in _key_map.items():
                if k in me.meters and me.meters[k].count > 0:
                    wlog[wk] = me.meters[k].median
            wandb.log(wlog, step=g_it)

    me.synchronize_between_processes()
    return (
        {k: meter.global_avg for k, meter in me.meters.items()},
        me.iter_time.time_preds(max_it - (g_it + 1) + (args.ep - ep) * 15),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Validation: teacher-forced greedy SR → image metrics + local saves
# ─────────────────────────────────────────────────────────────────────────────
def _try_load_ssim():
    """Return a callable ssim(pred, gt, data_range) or None."""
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
        import torch
        from skimage.metrics import structural_similarity as sk_ssim

        def _skimage_ssim(pred, gt, data_range=1.0):
            p = pred[0].permute(1, 2, 0).cpu().float().numpy()
            g = gt[0].permute(1, 2, 0).cpu().float().numpy()
            return torch.tensor(sk_ssim(p, g, data_range=data_range, channel_axis=2))

        return _skimage_ssim
    except ImportError:
        return None


@torch.no_grad()
def eval_sr(ep, args, trainer, ld_val):
    """
    Teacher-forced greedy SR evaluation on the full validation set.

    For each val sample:
      • LR-prefix token scales → ground-truth VQ tokens (no sampling)
      • HR-only token scales   → argmax of model logits (greedy)
    The finest-scale predicted tokens are decoded to a pixel image and
    compared with the HR ground truth using PSNR, SSIM, and LPIPS.

    Results:
      • PSNR / SSIM / LPIPS averages logged to wandb as val/* metrics.
      • First args.n_vis LR (bilinear-upscaled) and SR images saved to
        {local_out_dir_path}/val_vis/ep{ep:04d}/.

    Only runs on the master process.
    """
    if not dist.is_master():
        return

    from torchvision.utils import save_image

    vae   = trainer.vae_local
    model = trainer.var_wo_ddp
    Cvae  = vae.quantize.embedding.weight.shape[1]

    final_pn = args.patch_nums[-1]
    final_L  = final_pn * final_pn

    was_training = model.training
    model.eval()

    # image save directory (first n_vis samples)
    vis_dir = os.path.join(args.local_out_dir_path, 'val_vis', f'ep{ep:04d}')
    os.makedirs(vis_dir, exist_ok=True)

    # lazy-init SSIM
    ssim_fn = _try_load_ssim()

    # lazy-init LPIPS (cached on args to avoid reloading across epochs)
    lpips_fn = None
    try:
        if not hasattr(args, '_lpips_fn'):
            import lpips as _lpips_lib
            args._lpips_fn = _lpips_lib.LPIPS(net='alex').to(args.device).eval()
        lpips_fn = args._lpips_fn
    except ImportError:
        pass

    psnr_vals, ssim_vals, lpips_vals = [], [], []
    n_saved = 0

    for img_lq, img_gt, scales in ld_val:
        img_gt = img_gt.to(args.device)
        img_lq = img_lq.to(args.device)
        scales = scales.to(args.device)
        B      = img_gt.shape[0]

        # encode HR → teacher-forcing input + GT indices
        quant_z, gt_BL = trainer.encode_hr_tokens(img_gt, args.patch_nums)

        # LR global condition
        lr_cond_BD = model.encode_lr_condition(vae, img_lq)

        # forward pass (teacher forced, bf16)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(lr_cond_BD, quant_z.bfloat16(), args.patch_nums)

        # greedy: argmax for HR-only scales, GT tokens for LR-prefix scales
        pred_BL  = logits.float().argmax(dim=-1)
        final_BL = gt_BL.clone()
        for i, s in enumerate(scales.tolist()):
            boundary_pn = args.hr_size // s // PATCH_SIZE
            lr_n        = sum(1 for pn in args.patch_nums if pn <= boundary_pn)
            lr_tok_end  = trainer._token_cumsum[lr_n]
            final_BL[i, lr_tok_end:] = pred_BL[i, lr_tok_end:]

        # decode finest-scale tokens → HR pixel image
        finest_flat = final_BL[:, -final_L:].reshape(-1)
        quant_feat  = vae.quantize.get_codebook_entry(
            finest_flat, shape=(B, Cvae, final_pn, final_pn)
        )
        pred_imgs = vae.decode_tiled(quant_feat).clamp(-1, 1).float()   # [B, 3, H, W]

        sr_01 = (pred_imgs + 1) / 2                      # [B, 3, H, W]  in [0, 1]
        gt_01 = (img_gt    + 1) / 2                      # [B, 3, H, W]  in [0, 1]
        lq_up = F.interpolate(
            img_lq, size=(args.hr_size, args.hr_size),
            mode='bilinear', align_corners=False,
        ).clamp(0, 1)                                    # [B, 3, H, W]  in [0, 1]

        for i in range(B):
            sr_i = sr_01[i:i+1]   # [1, 3, H, W]
            gt_i = gt_01[i:i+1]

            # PSNR
            mse  = ((sr_i - gt_i) ** 2).mean()
            psnr = (-10.0 * torch.log10(mse.clamp(min=1e-8))).item()
            psnr_vals.append(psnr)

            # SSIM
            if ssim_fn is not None:
                try:
                    ssim_val = ssim_fn(sr_i, gt_i, data_range=1.0).item()
                except Exception:
                    ssim_val = float('nan')
            else:
                ssim_val = float('nan')
            ssim_vals.append(ssim_val)

            # LPIPS (expects [-1, 1])
            if lpips_fn is not None:
                lpips_val = lpips_fn(sr_i * 2 - 1, gt_i * 2 - 1).mean().item()
            else:
                lpips_val = float('nan')
            lpips_vals.append(lpips_val)

            # save LR and SR images for the first n_vis samples
            if n_saved < args.n_vis:
                s = scales[i].item()
                save_image(lq_up[i], os.path.join(vis_dir, f'{n_saved:04d}_scale{s}x_lr.png'))
                save_image(sr_01[i], os.path.join(vis_dir, f'{n_saved:04d}_scale{s}x_sr.png'))
            n_saved += 1

    avg_psnr  = sum(psnr_vals)  / len(psnr_vals)  if psnr_vals  else float('nan')
    avg_ssim  = sum(ssim_vals)  / len(ssim_vals)  if ssim_vals  else float('nan')
    avg_lpips = sum(lpips_vals) / len(lpips_vals) if lpips_vals else float('nan')

    print(f'[eval ep{ep}]  PSNR: {avg_psnr:.3f} dB  '
          f'SSIM: {avg_ssim:.4f}  LPIPS: {avg_lpips:.4f}  '
          f'({len(psnr_vals)} samples)  images → {vis_dir}')

    if args.wandb:
        import wandb
        wandb.log({
            'val/psnr':  avg_psnr,
            'val/ssim':  avg_ssim,
            'val/lpips': avg_lpips,
        }, step=ep)

    if was_training:
        model.train()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main_training():
    from utils import misc as _misc
    _misc.init_distributed_mode(local_out_path='.', timeout=30)

    args = get_args()

    timestamp    = args.ts or misc.time_str('%Y%m%d_%H%M%S')   # full precision for dir uniqueness
    ts_wandb     = misc.time_str('%Y%m%d_%H%M')                # date + hour:minute for run name
    args.local_out_dir_path = os.path.join(args.out_dir, f'SRd{args.depth}--{timestamp}')
    os.makedirs(args.local_out_dir_path, exist_ok=True)
    args.tb_log_dir_path = os.path.join(args.local_out_dir_path, f'tb-SRd{args.depth}')
    args.log_txt_path    = os.path.join(args.local_out_dir_path, 'log.txt')
    args.last_ckpt_path  = os.path.join(args.local_out_dir_path, 'sr-ckpt-last.pth')
    args.wp              = args.ep / 50   # warmup proportion

    # wandb – master process only
    if args.wandb and dist.is_master():
        import wandb
        wandb.login(key=WANDB_KEY)
        wandb.init(
            project=WANDB_PROJECT,
            entity=WANDB_ENTITY,
            name=f'{ts_wandb}_{args.exp_name}_d{args.depth}',
            config=vars(args),
            dir=args.local_out_dir_path,
        )

    torch.manual_seed(args.seed + dist.get_rank())

    tb_lg, trainer, start_ep, start_it, iters_train, ld_train, ld_val = build_everything(args)

    start_time  = time.time()
    best_L_mean = 999.

    # evaluate once before any training to establish the pretrained baseline
    if start_ep == 0:
        eval_sr(0, args, trainer, ld_val)
        dist.barrier()

    for ep in range(start_ep, args.ep):
        tb_lg.set_step(ep * iters_train)

        stats, (sec, remain_time, finish_time) = train_one_ep(
            ep, ep == start_ep, start_it if ep == start_ep else 0,
            args, tb_lg, ld_train, iters_train, trainer,
        )

        L_mean      = stats['Lm']
        best_L_mean = min(best_L_mean, L_mean)

        if dist.get_rank() == 0 and ((ep + 1) % args.save_every == 0 or (ep + 1) == args.ep):
            ckpt_path = os.path.join(args.local_out_dir_path, f'sr-ckpt-epo{ep}.pth')
            torch.save({
                'epoch':   ep + 1,
                'iter':    0,
                'trainer': trainer.state_dict(),
                'args':    vars(args),
            }, ckpt_path)
            print(f'[ckpt saved] {ckpt_path}')
        dist.barrier()

        print(f'[ep{ep}]  Lm: {best_L_mean:.3f} ({L_mean:.3f})  '
              f'Remain: {remain_time}  Finish: {finish_time}')
        tb_lg.update(head='SR_ep_loss', step=ep + 1, L_mean=L_mean)
        tb_lg.flush()

        # wandb epoch-level log
        if args.wandb and dist.is_master():
            import wandb
            wandb.log({
                'epoch/loss_mean_all_scales':      L_mean,
                'epoch/loss_mean_all_scales_best': best_L_mean,
                'epoch/loss_finest_scale':         stats.get('Lt',   float('nan')),
                'epoch/token_acc_mean_all_scales': stats.get('Accm', float('nan')),
                'epoch/token_acc_finest_scale':    stats.get('Acct', float('nan')),
            }, step=(ep + 1) * iters_train)

        # SR visualisation on validation set
        if (ep + 1) % args.eval_every == 0 or (ep + 1) == args.ep:
            eval_sr(ep + 1, args, trainer, ld_val)
        dist.barrier()

    total_time = f'{(time.time() - start_time) / 3600:.1f}h'
    print(f'\n[SR fine-tuning finished]  Total: {total_time}   best Lm: {best_L_mean:.3f}\n')

    gc.collect()
    torch.cuda.empty_cache()
    tb_lg.flush()
    tb_lg.close()

    if args.wandb and dist.is_master():
        import wandb
        wandb.finish()

    dist.barrier()


class NullDDP(torch.nn.Module):
    def __init__(self, module, *args, **kwargs):
        super().__init__()
        self.module  = module
        self.require_backward_grad_sync = False

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


if __name__ == '__main__':
    try:
        main_training()
    finally:
        dist.finalize()
        if isinstance(sys.stdout, misc.SyncPrint) and isinstance(sys.stderr, misc.SyncPrint):
            sys.stdout.close()
            sys.stderr.close()
