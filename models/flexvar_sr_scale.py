"""
FlexVARSR – Option 2: Scale-aligned LR residual conditioning.

The LR image is encoded by a CNN into a dense feature map [B, C, H/16, W/16].
At the start of the transformer forward pass that feature map is interpolated
to the spatial resolution of each VAR scale (pn × pn) and added as a residual
to the corresponding token positions in x_BLC, before any transformer block
runs.  This aligns LR spatial information with the coarse-to-fine generation
hierarchy.  AdaLN receives the global-average-pooled features as its condition.
"""

import math
from functools import partial
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import dist
from models.basic_var import AdaLNBeforeHead, AdaLNSelfAttn
from models.helpers import gumbel_softmax_with_rng, sample_with_top_k_top_p_
from models.flexvar import SharedAdaLin

try:
    from xformers.ops import memory_efficient_attention
    use_xformer = True
except ImportError:
    use_xformer = False


_DEPTH_TO_WIDTH = {
    16: (1024, 16),
    20: (1280, 20),
    24: (1536, 24),
}

_PATCH_NUMS = {
    256:  (1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
    512:  (1, 2, 3, 4, 6, 9, 13, 18, 24, 32),
    1024: (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64),
    1536: (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64, 96),
    2048: (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 21, 27, 36, 48, 64, 85, 128),
}


# ── LR encoder ────────────────────────────────────────────────────────────────

class LRScaleEncoder(nn.Module):
    """
    CNN backbone: RGB image → dense feature map at 1/16 input resolution.

    Architecture:
        3 → 64  conv3 s1
        64 → 128 conv3 s2   (/2)
        128 → 256 conv3 s2  (/4)
        256 → 512 conv3 s2  (/8)
        512 → C  conv3 s2   (/16)

    The output feature map is later interpolated to each VAR scale
    (1×1, 2×2, …, pn_max×pn_max) and added as residuals to token embeddings.
    """

    def __init__(self, out_dim: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3,   64,      3, 1, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64,  128,     3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256,     3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(256, 512,     3, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(512, out_dim, 3, 2, 1), nn.ReLU(inplace=True),
        )
        self.out_proj = nn.Conv2d(out_dim, out_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_proj(self.body(x))   # [B, C, H/16, W/16]


# ── main model ────────────────────────────────────────────────────────────────

class FlexVARSRScale(nn.Module):
    """
    FlexVARSR with scale-aligned LR residual injection.

    The CNN feature map is bilinearly interpolated to each VAR scale resolution
    (pn × pn) and added to the corresponding token block of x_BLC before the
    transformer runs.  This injects LR spatial information at the right
    granularity for each coarse-to-fine step.

    encode_lr_condition(img_lq) → lr_feat_map [B, C, h/16, w/16]
    forward(lr_feat_map, x_BLCv_wo_first_l, infer_patch_nums) → logits [B, L, V]
    """

    def __init__(
        self,
        vae_local,
        pretrained_path: str = None,
        hr_size: int = 2048,
        depth: int = 16,
        embed_dim: int = None,
        num_heads: int = None,
        mlp_ratio: float = 4.,
        drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = None,
        norm_eps: float = 1e-6,
        shared_aln: bool = False,
        cond_drop_rate: float = 0.1,
        token_dropout_p: float = 0.05,
        attn_l2_norm: bool = True,
        patch_nums: tuple = None,
        flash_if_available: bool = True,
        fused_if_available: bool = True,
    ):
        super().__init__()

        if embed_dim is None or num_heads is None:
            assert depth in _DEPTH_TO_WIDTH
            _w, _h = _DEPTH_TO_WIDTH[depth]
            embed_dim = embed_dim or _w
            num_heads = num_heads or _h

        if patch_nums is None:
            assert hr_size in _PATCH_NUMS
            patch_nums = _PATCH_NUMS[hr_size]

        if drop_path_rate is None:
            drop_path_rate = 0.1 * depth / 24

        assert embed_dim % num_heads == 0

        self.Cvae, self.V    = vae_local.Cvae, vae_local.vocab_size
        self.depth           = depth
        self.C = self.D      = embed_dim
        self.num_heads       = num_heads
        self.cond_drop_rate  = cond_drop_rate
        self.prog_si         = -1
        self.drop_path_rate  = drop_path_rate

        self.patch_nums: Tuple[int, ...] = patch_nums
        self.L        = sum(pn ** 2 for pn in patch_nums)
        self.first_l  = patch_nums[0] ** 2
        self.begin_ends, cur = [], 0
        for pn in patch_nums:
            self.begin_ends.append((cur, cur + pn ** 2))
            cur += pn ** 2
        self.num_stages_minus_1 = len(patch_nums) - 1
        self.rng = torch.Generator(device=dist.get_device())

        init_std = math.sqrt(1 / self.C / 3)

        self.word_embed = nn.Linear(self.Cvae, self.C)

        # ── scale-aligned LR encoder ──────────────────────────────────────────
        self.lr_encoder = LRScaleEncoder(out_dim=self.C)

        # Small MLP to project global-avg-pooled LR features → AdaLN condition
        self.lr_cond_proj = nn.Sequential(
            nn.Linear(self.C, self.C),
            nn.SiLU(),
            nn.Linear(self.C, self.C),
        )

        self.null_cond = nn.Parameter(torch.empty(1, self.C))
        nn.init.trunc_normal_(self.null_cond.data, mean=0, std=init_std)

        self.pos_start = nn.Parameter(torch.empty(1, self.first_l, self.C))
        nn.init.trunc_normal_(self.pos_start.data, mean=0, std=init_std)

        self.pos_1LC = nn.Parameter(self._make_pos_embed(h=32, w=32, d=self.C))

        self.shared_ada_lin = (
            nn.Sequential(nn.SiLU(inplace=False), SharedAdaLin(self.D, 6 * self.C))
            if shared_aln else nn.Identity()
        )
        norm_layer = partial(nn.LayerNorm, eps=norm_eps)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            AdaLNSelfAttn(
                cond_dim=self.D, shared_aln=shared_aln,
                block_idx=i, embed_dim=self.C, norm_layer=norm_layer,
                num_heads=num_heads, mlp_ratio=mlp_ratio,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=dpr[i], last_drop_p=0 if i == 0 else dpr[i - 1],
                attn_l2_norm=attn_l2_norm,
                flash_if_available=flash_if_available,
                fused_if_available=fused_if_available,
            )
            for i in range(depth)
        ])
        self.using_fused_add_norm_fn = any(b.fused_add_norm_fn is not None for b in self.blocks)

        self._rebuild_attn_mask()

        self.head_nm  = AdaLNBeforeHead(self.C, self.D, norm_layer=norm_layer)
        self.head     = nn.Linear(self.C, self.V)
        self.tok_dropout = nn.Dropout(token_dropout_p)

        if pretrained_path:
            self._load_pretrained(pretrained_path)
        else:
            self.init_weights()

        print(f'[FlexVARSRScale] depth={depth}  embed_dim={embed_dim}  '
              f'hr_size={hr_size}  params={self.get_num_params()/1e6:.1f}M')

    # ─────────────────────────────────────────────────────────────────────────
    # Init helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _load_pretrained(self, path: str):
        ckpt  = torch.load(path, map_location='cpu')
        state = ckpt.get('trainer', ckpt)
        if 'var_wo_ddp' in state:
            state = state['var_wo_ddp']

        skip_prefix = ('class_emb', 'uniform_prob', 'attn_bias_for_masking')
        state = {k: v for k, v in state.items()
                 if not any(k.startswith(p) for p in skip_prefix)}

        missing, unexpected = self.load_state_dict(state, strict=False)

        expected_missing = {'lr_encoder', 'lr_cond_proj', 'null_cond', 'attn_bias_for_masking'}
        real_missing  = [k for k in missing if not any(s in k for s in expected_missing)]
        newly_added   = [k for k in missing if     any(s in k for s in expected_missing)]

        print(f'[FlexVARSRScale] loaded pretrained backbone from {path}')
        if newly_added:   print(f'  newly added (random init): {newly_added}')
        if real_missing:  print(f'  WARNING – unexpected missing keys: {real_missing}')
        if unexpected:    print(f'  WARNING – unexpected keys in ckpt: {unexpected}')

        init_std = math.sqrt(1 / self.C / 3)
        for m in self.lr_encoder.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: m.bias.data.zero_()
        for m in self.lr_cond_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight.data, mean=0, std=init_std)
                if m.bias is not None: m.bias.data.zero_()
        nn.init.trunc_normal_(self.null_cond.data, mean=0, std=init_std)

    def init_weights(self, init_adaln=0.5, init_adaln_gamma=1e-5,
                     init_head=0.02, init_std=0.02):
        if init_std < 0: init_std = (1 / self.C / 3) ** 0.5
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight.data, std=init_std)
                if m.bias is not None: m.bias.data.zero_()
            elif isinstance(m, nn.LayerNorm):
                if m.weight is not None: m.weight.data.fill_(1.)
                if m.bias   is not None: m.bias.data.zero_()
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data, mode='fan_out', nonlinearity='relu')
                if m.bias is not None: m.bias.data.zero_()
        if init_head >= 0:
            self.head.weight.data.mul_(init_head)
            self.head.bias.data.zero_()
        if isinstance(self.head_nm, AdaLNBeforeHead):
            self.head_nm.ada_lin[-1].weight.data.mul_(init_adaln)
            if self.head_nm.ada_lin[-1].bias is not None:
                self.head_nm.ada_lin[-1].bias.data.zero_()
        for sab in self.blocks:
            sab.attn.proj.weight.data.div_(math.sqrt(2 * self.depth))
            sab.ffn.fc2.weight.data.div_(math.sqrt(2 * self.depth))
            if hasattr(sab, 'ada_lin'):
                sab.ada_lin[-1].weight.data[2*self.C:].mul_(init_adaln)
                sab.ada_lin[-1].weight.data[:2*self.C].mul_(init_adaln_gamma)
                if sab.ada_lin[-1].bias is not None: sab.ada_lin[-1].bias.data.zero_()

    # ─────────────────────────────────────────────────────────────────────────
    # LR → spatial feature map
    # ─────────────────────────────────────────────────────────────────────────

    def encode_lr_condition(self, img_lq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img_lq : [B, 3, h, w]  float32 in [0, 1]
        Returns:
            lr_feat_map : [B, C, h/16, w/16]  (passed directly to forward)
        """
        return self.lr_encoder(img_lq.to(next(self.lr_encoder.parameters()).dtype))

    # ─────────────────────────────────────────────────────────────────────────
    # Scale-aligned residuals
    # ─────────────────────────────────────────────────────────────────────────

    def _build_scale_residuals(
        self,
        lr_feat_map: torch.Tensor,   # [B, C, h_lr, w_lr]
        patch_nums: tuple,
        drop_mask: torch.Tensor,     # [B] bool
    ) -> torch.Tensor:
        """
        For each VAR scale pn_i, bilinearly interpolate lr_feat_map to pn_i×pn_i,
        reshape to [B, pn_i², C], and concatenate along the token axis.

        Returns residuals [B, L, C] in the same token layout as x_BLC.
        """
        B = lr_feat_map.shape[0]
        parts = []
        for pn in patch_nums:
            feat = F.interpolate(lr_feat_map, size=(pn, pn),
                                 mode='bilinear', align_corners=False)
            tokens = feat.reshape(B, self.C, pn * pn).permute(0, 2, 1)   # [B, pn², C]
            parts.append(tokens)
        residuals = torch.cat(parts, dim=1)   # [B, L, C]

        # Zero out dropped samples (equivalent to "no LR condition")
        residuals = residuals * (~drop_mask).float().view(B, 1, 1)
        return residuals

    # ─────────────────────────────────────────────────────────────────────────
    # Position embedding
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _make_pos_embed(h: int, w: int, d: int) -> torch.Tensor:
        assert d % 2 == 0
        enc = torch.zeros(h, w, d)
        ys, xs = torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32)
        yg, xg = torch.meshgrid(ys, xs, indexing='ij')
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d))
        enc[:, :, 0::2] = torch.sin(yg.unsqueeze(-1) * div)
        enc[:, :, 1::2] = torch.cos(xg.unsqueeze(-1) * div)
        return enc.unsqueeze(0).permute(0, 3, 1, 2)

    def _get_pos_1LC(self, patch_nums: tuple) -> torch.Tensor:
        parts = []
        for hw in patch_nums:
            p = F.interpolate(self.pos_1LC, size=(hw, hw), mode='area')
            p = p.reshape(1, self.pos_1LC.shape[1], -1).permute(0, 2, 1)
            parts.append(p)
        return torch.cat(parts, dim=1)

    # ─────────────────────────────────────────────────────────────────────────
    # Patch / mask bookkeeping
    # ─────────────────────────────────────────────────────────────────────────

    def _rebuild_attn_mask(self):
        d    = torch.cat([torch.full((pn*pn,), i) for i, pn in enumerate(self.patch_nums)]).view(1, self.L, 1)
        dT   = d.transpose(1, 2)
        mask = torch.where(d >= dT, 0., -torch.inf).reshape(1, 1, self.L, self.L)
        if use_xformer:
            b, c, l, _ = mask.shape
            l_ = (l + 7) // 8 * 8
            padded = torch.full((b, c, l_, l_), -torch.inf)
            padded[:, :, :l, :l] = mask
            padded[:, :, l:, l:] = 0.
            mask = padded
        dev = self.attn_bias_for_masking.device if hasattr(self, 'attn_bias_for_masking') else 'cpu'
        mask = mask.to(dev).contiguous()
        if hasattr(self, 'attn_bias_for_masking'):
            self.attn_bias_for_masking = mask
        else:
            self.register_buffer('attn_bias_for_masking', mask)

    def update_patch_related(self, patch_nums: tuple):
        self.patch_nums         = patch_nums
        self.L                  = sum(pn ** 2 for pn in patch_nums)
        self.first_l            = patch_nums[0] ** 2
        self.num_stages_minus_1 = len(patch_nums) - 1
        self.begin_ends, cur = [], 0
        for pn in patch_nums:
            self.begin_ends.append((cur, cur + pn ** 2))
            cur += pn ** 2
        self._rebuild_attn_mask()

    # ─────────────────────────────────────────────────────────────────────────
    # Core forward
    # ─────────────────────────────────────────────────────────────────────────

    def get_logits(self, h_or_h_and_residual, cond_BD):
        if not isinstance(h_or_h_and_residual, torch.Tensor):
            h, resi = h_or_h_and_residual
            h = resi + self.blocks[-1].drop_path(h)
        else:
            h = h_or_h_and_residual
        return self.head(self.head_nm(h, cond_BD))

    def forward(
        self,
        lr_feat_map: torch.Tensor,           # [B, C, h_lr, w_lr]
        x_BLCv_wo_first_l: torch.Tensor,     # [B, L - first_l, Cvae]
        infer_patch_nums: tuple,
    ) -> torch.Tensor:
        """Returns logits [B, L, V]."""
        self.update_patch_related(infer_patch_nums)
        B = x_BLCv_wo_first_l.shape[0]

        with torch.cuda.amp.autocast(enabled=False):
            # Global AdaLN condition from mean-pooled LR features
            cond_BD_raw = lr_feat_map.mean(dim=[2, 3])   # [B, C]
            cond_BD_raw = self.lr_cond_proj(
                cond_BD_raw.to(self.lr_cond_proj[0].weight.dtype)
            )

            # CFG dropout
            drop_mask = torch.rand(B, device=lr_feat_map.device) < self.cond_drop_rate
            cond_BD   = torch.where(
                drop_mask.unsqueeze(1),
                self.null_cond.expand(B, -1),
                cond_BD_raw,
            )

            # AR tokens
            sos = cond_BD.unsqueeze(1).expand(B, self.first_l, -1) \
                + self.pos_start.expand(B, self.first_l, -1)

            if self.prog_si == 0:
                x_BLC = sos
            else:
                x_BLC = torch.cat(
                    (sos, self.word_embed(x_BLCv_wo_first_l.to(sos.dtype))),
                    dim=1,
                )
            x_BLC = x_BLC + self._get_pos_1LC(self.patch_nums)[:, :self.L]

            # Scale-aligned LR residuals injected before transformer
            lr_residuals = self._build_scale_residuals(
                lr_feat_map.to(x_BLC.dtype), self.patch_nums, drop_mask
            )
            x_BLC = x_BLC + lr_residuals

        attn_bias      = self.attn_bias_for_masking
        cond_BD_or_gss = self.shared_ada_lin(cond_BD)

        main_type      = torch.matmul(x_BLC.new_ones(8, 8), x_BLC.new_ones(8, 8)).dtype
        x_BLC          = x_BLC.to(main_type)
        cond_BD_or_gss = cond_BD_or_gss.to(main_type)
        attn_bias      = attn_bias.to(main_type)

        for b in self.blocks:
            x_BLC = b(x=x_BLC, cond_BD=cond_BD_or_gss, attn_bias=attn_bias)

        return self.get_logits(x_BLC, cond_BD)   # [B, L, V]

    # ─────────────────────────────────────────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────────────────────────────────────────

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def extra_repr(self):
        return f'depth={self.depth}  C={self.C}  patch_nums={self.patch_nums}'


def build_flexvar_sr_scale(
    vae_local,
    depth: int = 16,
    hr_size: int = 2048,
    patch_nums: tuple = None,
    pretrained_path: str = None,
    device: str = 'cpu',
) -> FlexVARSRScale:
    return FlexVARSRScale(
        vae_local=vae_local,
        depth=depth,
        hr_size=hr_size,
        patch_nums=patch_nums,
        pretrained_path=pretrained_path,
    ).to(device)
