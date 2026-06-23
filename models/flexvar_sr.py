import math
from functools import partial
from typing import Optional, Tuple, Union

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


# depth → (embed_dim, num_heads)  matches the pretrained FlexVAR configs
_DEPTH_TO_WIDTH = {
    16: (1024, 16),
    20: (1280, 20),
    24: (1536, 24),
}

# patch_nums for each HR target resolution  (patch_size = 16)
_PATCH_NUMS = {
    256:  (1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
    512:  (1, 2, 3, 4, 6, 9, 13, 18, 24, 32),
    1024: (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64),
    1536: (1, 2, 3, 4, 5, 7, 9, 12, 16, 21, 27, 36, 48, 64, 96),
    2048: (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 21, 27, 36, 48, 64, 85, 128),
}


class FlexVARSR(nn.Module):
    """
    FlexVAR adapted for super-resolution fine-tuning.

    Changes vs. FlexVAR:
      - class_emb (num_classes × C) is removed.
      - lr_cond_proj: a 2-layer MLP that maps pooled LR VQ-features [B, Cvae]
        to a condition vector [B, C], injected into every AdaLN block.
      - null_cond: learnable null-condition token for CFG (replaces the
        num_classes "unconditional" class token in the original model).
      - pretrained_path: if given, backbone weights are loaded from a
        FlexVAR checkpoint at construction time.

    Forward interface:
      forward(lr_cond_BD, x_BLCv_wo_first_l, infer_patch_nums)
        lr_cond_BD            [B, C]           from encode_lr_condition()
        x_BLCv_wo_first_l     [B, L-first_l, Cvae]
    """

    def __init__(
        self,
        vae_local,
        # ── SR options ──────────────────────────────────────────────────────
        pretrained_path: str = None,
        hr_size: int = 2048,
        # ── model dims (auto-derived from depth if not given) ────────────────
        depth: int = 16,
        embed_dim: int = None,      # if None → inferred from depth
        num_heads: int = None,      # if None → inferred from depth
        # ── shared FlexVAR hyper-params ──────────────────────────────────────
        mlp_ratio: float = 4.,
        drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = None,   # if None → 0.1 * depth/24
        norm_eps: float = 1e-6,
        shared_aln: bool = False,
        cond_drop_rate: float = 0.1,    # probability of dropping LR cond (for CFG)
        token_dropout_p: float = 0.05,
        attn_l2_norm: bool = True,
        patch_nums: tuple = None,       # if None → looked up from hr_size
        flash_if_available: bool = True,
        fused_if_available: bool = True,
    ):
        super().__init__()

        # ── resolve dims ─────────────────────────────────────────────────────
        if embed_dim is None or num_heads is None:
            assert depth in _DEPTH_TO_WIDTH, \
                f'depth={depth} not in {list(_DEPTH_TO_WIDTH)}; pass embed_dim/num_heads explicitly.'
            _w, _h = _DEPTH_TO_WIDTH[depth]
            embed_dim = embed_dim or _w
            num_heads = num_heads or _h

        if patch_nums is None:
            assert hr_size in _PATCH_NUMS, \
                f'hr_size={hr_size} not in {list(_PATCH_NUMS)}; pass patch_nums explicitly.'
            patch_nums = _PATCH_NUMS[hr_size]

        if drop_path_rate is None:
            drop_path_rate = 0.1 * depth / 24

        assert embed_dim % num_heads == 0

        # ── bookkeeping ───────────────────────────────────────────────────────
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

        # 1. word embedding (identical to FlexVAR)
        self.word_embed = nn.Linear(self.Cvae, self.C)

        # 2. LR condition encoder  ← replaces class_emb
        #    Pooled LR VQ-features [B, Cvae] → condition [B, C]
        self.lr_cond_proj = nn.Sequential(
            nn.Linear(self.Cvae, self.C),
            nn.SiLU(),
            nn.Linear(self.C, self.C),
        )
        # Null condition for CFG  (replaces "num_classes" unconditional token)
        self.null_cond = nn.Parameter(torch.empty(1, self.C))
        nn.init.trunc_normal_(self.null_cond.data, mean=0, std=init_std)

        # start-of-sequence positional bias (identical to FlexVAR)
        self.pos_start = nn.Parameter(torch.empty(1, self.first_l, self.C))
        nn.init.trunc_normal_(self.pos_start.data, mean=0, std=init_std)

        # 3. 2-D rotary position embedding (identical to FlexVAR)
        self.pos_1LC = nn.Parameter(
            self._make_pos_embed(h=32, w=32, d=self.C)
        )

        # 4. backbone transformer blocks (identical to FlexVAR)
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

        # 5. causal attention mask for training
        self._rebuild_attn_mask()

        # 6. prediction head (identical to FlexVAR)
        self.head_nm  = AdaLNBeforeHead(self.C, self.D, norm_layer=norm_layer)
        self.head     = nn.Linear(self.C, self.V)
        self.tok_dropout = nn.Dropout(token_dropout_p)

        # ── load pretrained backbone ──────────────────────────────────────────
        if pretrained_path:
            self._load_pretrained(pretrained_path)
        else:
            self.init_weights()

        print(f'[FlexVARSR] depth={depth}  embed_dim={embed_dim}  '
              f'hr_size={hr_size}  params={self.get_num_params()/1e6:.1f}M')

    # ─────────────────────────────────────────────────────────────────────────
    # Initialisation helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _load_pretrained(self, path: str):
        ckpt = torch.load(path, map_location='cpu')
        state = ckpt.get('trainer', ckpt)
        if 'var_wo_ddp' in state:
            state = state['var_wo_ddp']

        # drop keys that don't belong in FlexVARSR or have shape tied to the
        # original token-sequence length (attn_bias_for_masking is rebuilt at init)
        skip_prefix = ('class_emb', 'uniform_prob', 'attn_bias_for_masking')
        state = {k: v for k, v in state.items()
                 if not any(k.startswith(p) for p in skip_prefix)}

        missing, unexpected = self.load_state_dict(state, strict=False)

        # these keys are expected: new SR params + rebuilt buffer (excluded above)
        expected_missing = {'lr_cond_proj', 'null_cond', 'attn_bias_for_masking'}
        real_missing   = [k for k in missing if not any(s in k for s in expected_missing)]
        newly_added    = [k for k in missing if     any(s in k for s in expected_missing)]

        print(f'[FlexVARSR] loaded pretrained backbone from {path}')
        if newly_added:
            print(f'  newly added (random init): {newly_added}')
        if real_missing:
            print(f'  WARNING – unexpected missing keys: {real_missing}')
        if unexpected:
            print(f'  WARNING – unexpected keys in ckpt: {unexpected}')

        # Explicitly re-init the new SR-specific params with a small std that
        # matches class_emb in the original model (std = sqrt(1/C/3)).
        # Default kaiming_uniform_ leaves lr_cond_proj[2].weight near float32
        # max, which overflows in bfloat16 and causes NaN in the first forward.
        init_std = math.sqrt(1 / self.C / 3)
        for m in self.lr_cond_proj.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight.data, mean=0, std=init_std)
                if m.bias is not None:
                    m.bias.data.zero_()
        nn.init.trunc_normal_(self.null_cond.data, mean=0, std=init_std)

    def init_weights(self, init_adaln=0.5, init_adaln_gamma=1e-5,
                     init_head=0.02, init_std=0.02, conv_std_or_gain=0.02):
        if init_std < 0:
            init_std = (1 / self.C / 3) ** 0.5
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight.data, std=init_std)
                if m.bias is not None: m.bias.data.zero_()
            elif isinstance(m, nn.Embedding):
                nn.init.trunc_normal_(m.weight.data, std=init_std)
                if m.padding_idx is not None: m.weight.data[m.padding_idx].zero_()
            elif isinstance(m, (nn.LayerNorm,)):
                if m.weight is not None: m.weight.data.fill_(1.)
                if m.bias   is not None: m.bias.data.zero_()
        if init_head >= 0:
            self.head.weight.data.mul_(init_head)
            self.head.bias.data.zero_()
        if isinstance(self.head_nm, AdaLNBeforeHead):
            self.head_nm.ada_lin[-1].weight.data.mul_(init_adaln)
            if self.head_nm.ada_lin[-1].bias is not None:
                self.head_nm.ada_lin[-1].bias.data.zero_()
        for i, sab in enumerate(self.blocks):
            sab.attn.proj.weight.data.div_(math.sqrt(2 * self.depth))
            sab.ffn.fc2.weight.data.div_(math.sqrt(2 * self.depth))
            if hasattr(sab, 'ada_lin'):
                sab.ada_lin[-1].weight.data[2*self.C:].mul_(init_adaln)
                sab.ada_lin[-1].weight.data[:2*self.C].mul_(init_adaln_gamma)
                if sab.ada_lin[-1].bias is not None: sab.ada_lin[-1].bias.data.zero_()

    # ─────────────────────────────────────────────────────────────────────────
    # LR → condition
    # ─────────────────────────────────────────────────────────────────────────

    def encode_lr_condition(self, vae_local, img_lq: torch.Tensor) -> torch.Tensor:
        """
        Encode a batch of LR images into a condition vector for each transformer block.

        Args:
            vae_local : frozen VQ-VAE (not stored in this module)
            img_lq    : [B, 3, h, w]  float32 in [0, 1]

        Returns:
            lr_cond_BD : [B, C]  (pass directly to forward())
        """
        with torch.no_grad():
            h = vae_local.encode_conti(img_lq)      # [B, Cvae, h//f, w//f]
            lr_feat = h.mean(dim=[2, 3])             # [B, Cvae]  global-average-pool
        return self.lr_cond_proj(lr_feat.to(self.lr_cond_proj[0].weight.dtype))   # [B, C]

    # ─────────────────────────────────────────────────────────────────────────
    # Position embedding
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _make_pos_embed(h: int, w: int, d: int) -> torch.Tensor:
        assert d % 2 == 0
        enc = torch.zeros(h, w, d)
        ys = torch.arange(h, dtype=torch.float32)
        xs = torch.arange(w, dtype=torch.float32)
        yg, xg = torch.meshgrid(ys, xs, indexing='ij')
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * -(math.log(10000.0) / d))
        enc[:, :, 0::2] = torch.sin(yg.unsqueeze(-1) * div)
        enc[:, :, 1::2] = torch.cos(xg.unsqueeze(-1) * div)
        return enc.unsqueeze(0).permute(0, 3, 1, 2)  # 1 C H W

    def _get_pos_1LC(self, patch_nums: tuple) -> torch.Tensor:
        parts = []
        for hw in patch_nums:
            p = F.interpolate(self.pos_1LC, size=(hw, hw), mode='area')
            p = p.reshape(1, self.pos_1LC.shape[1], -1).permute(0, 2, 1)
            parts.append(p)
        return torch.cat(parts, dim=1)  # [1, L, C]

    # ─────────────────────────────────────────────────────────────────────────
    # Patch / mask bookkeeping (identical to FlexVAR)
    # ─────────────────────────────────────────────────────────────────────────

    def _rebuild_attn_mask(self):
        d = torch.cat([torch.full((pn*pn,), i) for i, pn in enumerate(self.patch_nums)]).view(1, self.L, 1)
        dT = d.transpose(1, 2)
        mask = torch.where(d >= dT, 0., -torch.inf).reshape(1, 1, self.L, self.L)
        # xformers cutlass kernel requires the last two dims to be a multiple of 8
        # (stride alignment); pad to the next multiple of 8 and zero-fill the pad rows/cols
        if use_xformer:
            b, c, l, _ = mask.shape
            l_ = (l + 7) // 8 * 8
            padded = torch.full((b, c, l_, l_), -torch.inf)
            padded[:, :, :l, :l] = mask
            padded[:, :, l:, l:] = 0.
            mask = padded
        if hasattr(self, 'attn_bias_for_masking'):
            self.attn_bias_for_masking = mask.to(self.attn_bias_for_masking.device).contiguous()
        else:
            self.register_buffer('attn_bias_for_masking', mask.contiguous())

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
        lr_cond_BD: torch.Tensor,            # [B, C]  from encode_lr_condition()
        x_BLCv_wo_first_l: torch.Tensor,     # [B, L - first_l, Cvae]
        infer_patch_nums: tuple,
    ) -> torch.Tensor:
        """Returns logits [B, L, V]."""
        
        self.update_patch_related(infer_patch_nums)
        B = x_BLCv_wo_first_l.shape[0]

        with torch.cuda.amp.autocast(enabled=False):
            # CFG condition dropout: replace with null_cond with probability cond_drop_rate
            drop_mask = torch.rand(B, device=lr_cond_BD.device) < self.cond_drop_rate
            cond_BD = torch.where(
                drop_mask.unsqueeze(1),
                self.null_cond.expand(B, -1),
                lr_cond_BD,
            )

            # start-of-sequence tokens (same as FlexVAR sos)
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

        attn_bias        = self.attn_bias_for_masking
        cond_BD_or_gss   = self.shared_ada_lin(cond_BD)

        # cast to compute dtype
        main_type        = torch.matmul(x_BLC.new_ones(8, 8), x_BLC.new_ones(8, 8)).dtype
        x_BLC            = x_BLC.to(main_type)
        cond_BD_or_gss   = cond_BD_or_gss.to(main_type)
        attn_bias        = attn_bias.to(main_type)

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


# ── convenience builder ───────────────────────────────────────────────────────

def build_flexvar_sr(
    vae_local,
    depth: int = 16,
    hr_size: int = 2048,
    patch_nums: tuple = None,    # if None → derived from hr_size
    pretrained_path: str = None,
    device: str = 'cpu',
) -> FlexVARSR:
    model = FlexVARSR(
        vae_local=vae_local,
        depth=depth,
        hr_size=hr_size,
        patch_nums=patch_nums,
        pretrained_path=pretrained_path,
    ).to(device)
    return model
