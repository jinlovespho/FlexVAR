from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

import dist
from models.flexvar_sr import FlexVARSR
from utils.amp_sc import AmpOptimizer
from utils.misc import MetricLogger, TensorboardLogger

Ten  = torch.Tensor
FTen = torch.Tensor
ITen = torch.LongTensor

PATCH_SIZE = 16   # VAE spatial down-factor per token


class SRTrainer:
    """
    Trainer for FlexVARSR super-resolution fine-tuning.

    Key differences from VARTrainer
    --------------------------------
    * Condition: LR image → lr_cond_BD via FlexVARSR.encode_lr_condition(),
      replaces the class-label embedding.
    * Loss mask: cross-entropy is computed ONLY on HR-only tokens (scales
      whose token resolution is strictly larger than the LR input resolution).
      The LR-prefix tokens are excluded from the loss so the model is not
      penalised for reconstructing structure it was already given.
    * No flexible patch-num sampling (gen_curr_patch_nums):  SR training
      always uses the full patch_nums sequence.
    """

    def __init__(
        self,
        device,
        patch_nums: Tuple[int, ...],
        resos: Tuple[int, ...],
        hr_size: int,
        vae_local,
        var_wo_ddp: FlexVARSR,
        var: DDP,
        var_opt: AmpOptimizer,
        label_smooth: float = 0.0,
    ):
        self.var, self.vae_local = var, vae_local
        self.var_wo_ddp: FlexVARSR = var_wo_ddp
        self.var_opt = var_opt

        # give the model its own RNG on the right device
        del self.var_wo_ddp.rng
        self.var_wo_ddp.rng = torch.Generator(device=device)

        self.label_smooth = label_smooth
        self.train_loss = nn.CrossEntropyLoss(label_smoothing=label_smooth, reduction='none')
        self.val_loss   = nn.CrossEntropyLoss(label_smoothing=0.0,          reduction='mean')

        self.patch_nums = patch_nums
        self.resos      = resos
        self.hr_size    = hr_size
        self.L          = sum(pn * pn for pn in patch_nums)
        self.last_l     = patch_nums[-1] * patch_nums[-1]

        # cumulative token-count boundaries: _token_cumsum[i] = tokens up to (not incl.) scale i
        self._token_cumsum = [0]
        self.begin_ends: list = []
        cur = 0
        for pn in patch_nums:
            self.begin_ends.append((cur, cur + pn * pn))
            cur += pn * pn
            self._token_cumsum.append(cur)

        self.device = device

    # ─────────────────────────────────────────────────────────────────────────
    # HR image → teacher-forcing tokens + ground-truth indices
    # ─────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def encode_hr_tokens(
        self, img_gt: FTen, patch_nums: Tuple[int, ...]
    ) -> Tuple[FTen, ITen]:
        """
        Encode an HR image batch through the frozen VQ-VAE at every scale.

        Returns
        -------
        quant_z  : [B, L - last_l, Cvae]  teacher-forcing input (x_BLCv_wo_first_l)
        gt_BL    : [B, L]                 ground-truth token indices for loss
        """
        h   = self.vae_local.encode_conti(img_gt)   # [B, Cvae, H/f, W/f]  continuous
        end = len(patch_nums) - 1
        all_quant  = []
        all_indices = []

        for num, curr_hw in enumerate(patch_nums):
            _h = F.interpolate(h.clone(), size=(curr_hw, curr_hw), mode='area')
            quant, _, log = self.vae_local.quantize(_h)
            all_indices.append(log[-1].view(quant.shape[0], -1))   # [B, pn²]

            if num != end:
                next_hw    = patch_nums[num + 1]
                next_quant = F.interpolate(quant, size=(next_hw, next_hw), mode='bicubic')
                all_quant.append(next_quant.reshape(quant.shape[0], quant.shape[1], -1))

        quant_z = torch.cat(all_quant, dim=2).permute(0, 2, 1)   # [B, L-last_l, Cvae]
        gt_BL   = torch.cat(all_indices, dim=1)                   # [B, L]
        return quant_z, gt_BL

    # ─────────────────────────────────────────────────────────────────────────
    # Per-sample HR-only loss mask
    # ─────────────────────────────────────────────────────────────────────────

    def _hr_loss_mask(self, scales: ITen) -> FTen:
        """
        Build a [B, L] float mask that is 1 only on HR-only tokens and 0
        on LR-prefix tokens.  Each row is normalised so it sums to 1.

        The LR prefix for scale s is defined as all scales whose patch_num
        satisfies  pn  ≤  hr_size // s // PATCH_SIZE.
        """
        B    = scales.shape[0]
        mask = torch.zeros(B, self.L, device=scales.device)
        for i, s in enumerate(scales.tolist()):
            boundary_pn        = self.hr_size // s // PATCH_SIZE
            lr_prefix_n_scales = sum(1 for pn in self.patch_nums if pn <= boundary_pn)
            lr_token_end       = self._token_cumsum[lr_prefix_n_scales]
            mask[i, lr_token_end:] = 1.0
        return mask / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    # ─────────────────────────────────────────────────────────────────────────
    # Core training step
    # ─────────────────────────────────────────────────────────────────────────

    def train_step(
        self,
        it: int,
        g_it: int,
        stepping: bool,
        metric_lg: MetricLogger,
        tb_lg: TensorboardLogger,
        img_gt: FTen,    # [B, 3, H, W]  in [-1, 1]   HR ground truth
        img_lq: FTen,    # [B, 3, h, w]  in [ 0, 1]   LR condition
        scales: ITen,    # [B]            SR scale factors (4 / 8 / 16)
    ) -> Tuple[Optional[Union[Ten, float]], Optional[float]]:

        B, V = img_gt.shape[0], self.vae_local.vocab_size
        self.var.require_backward_grad_sync = stepping

        # 1. Encode HR image at all scales → teacher-forcing tokens + GT indices
        quant_z, gt_BL = self.encode_hr_tokens(img_gt, self.patch_nums)

        # 2. Encode LR image → condition vector (VAE frozen, lr_cond_proj trains)
        lr_cond_BD = self.var_wo_ddp.encode_lr_condition(self.vae_local, img_lq)

        # 3. Forward pass through FlexVARSR
        with self.var_opt.amp_ctx:
            logits_BLV = self.var(lr_cond_BD, quant_z, self.patch_nums)

            # 4. Per-token cross-entropy
            loss_per_tok = self.train_loss(
                logits_BLV.view(-1, V), gt_BL.view(-1)
            ).view(B, -1)   # [B, L]

            # 5. Zero out LR-prefix tokens; sum over HR tokens, mean over batch
            loss_mask = self._hr_loss_mask(scales)   # [B, L]
            loss = (loss_per_tok * loss_mask).sum(dim=-1).mean()

        # 6. Backward + gradient clip + optimiser step
        grad_norm, scale_log2 = self.var_opt.backward_clip_step(loss=loss, stepping=stepping)

        # 7. Logging (cheaply skip most iterations)
        pred_BL = logits_BLV.data.argmax(dim=-1)
        if it == 0 or it % metric_lg.log_iters == 0:
            Lmean    = self.val_loss(logits_BLV.data.view(-1, V), gt_BL.view(-1)).item()
            acc_mean = (pred_BL == gt_BL).float().mean().item() * 100
            # tail metrics on the last (finest) scale only
            hr_bg, hr_ed = self.begin_ends[-1]
            Ltail    = self.val_loss(
                logits_BLV.data[:, hr_bg:hr_ed].reshape(-1, V),
                gt_BL[:, hr_bg:hr_ed].reshape(-1),
            ).item()
            acc_tail = (pred_BL[:, hr_bg:hr_ed] == gt_BL[:, hr_bg:hr_ed]).float().mean().item() * 100
            grad_norm_val = grad_norm.item() if isinstance(grad_norm, torch.Tensor) else (grad_norm or 0.)
            metric_lg.update(Lm=Lmean, Lt=Ltail, Accm=acc_mean, Acct=acc_tail, tnm=grad_norm_val)

        return grad_norm, scale_log2

    # ─────────────────────────────────────────────────────────────────────────
    # Checkpoint helpers  (mirrors VARTrainer interface)
    # ─────────────────────────────────────────────────────────────────────────

    def get_config(self) -> dict:
        return {
            'patch_nums': self.patch_nums,
            'resos':      self.resos,
            'hr_size':    self.hr_size,
            'label_smooth': self.label_smooth,
        }

    def state_dict(self) -> dict:
        state = {'config': self.get_config()}
        for k in ('var_wo_ddp', 'vae_local', 'var_opt'):
            m = getattr(self, k)
            if m is not None:
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod
                state[k] = m.state_dict()
        return state

    def load_state_dict(self, state: dict, strict: bool = True, skip_vae: bool = False):
        for k in ('var_wo_ddp', 'vae_local', 'var_opt'):
            if skip_vae and 'vae' in k:
                continue
            m = getattr(self, k)
            if m is not None:
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod
                ret = m.load_state_dict(state[k], strict=strict)
                if ret is not None:
                    missing, unexpected = ret
                    if missing:
                        print(f'[SRTrainer.load] {k} missing:    {missing}')
                    if unexpected:
                        print(f'[SRTrainer.load] {k} unexpected: {unexpected}')
        config = state.get('config', {})
        for k, v in self.get_config().items():
            if config.get(k) != v:
                msg = f'[SRTrainer.load] config mismatch: {k}={v}  (ckpt={config.get(k)})'
                if strict:
                    raise AttributeError(msg)
                else:
                    print(msg)
