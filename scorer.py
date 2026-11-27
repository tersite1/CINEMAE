# scorer.py

import torch
import torch.nn as nn
import torch._dynamo
from transformers import ViTMAEForPreTraining
from typing import Optional

class MAEZeroShotScorer(nn.Module):
    """
    S1: masked-patch conditional NLL mean
    S2: masked-patch NLL spread (max - min)  
    S3: DetectGPT-like curvature proxy via multiple mask patterns
    
    HuggingFace ViTMAEForPreTraining  (model.py )
    """

    def __init__(self, img_size=224, patch_size=16, mae_model_name='vit_large_patch16_224.mae',
                 mask_ratio=0.75, eps=1e-8, num_masks_base=1, num_masks_s3=5):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.eps = eps
        self.num_masks_base = max(1, int(num_masks_base))
        self.num_masks_s3 = max(0, int(num_masks_s3))

        hf_name = self._guess_hf_name_from_config(mae_model_name)
        print(f"[HF Scorer] Loading ViTMAE: {hf_name}")
        self.mae = ViTMAEForPreTraining.from_pretrained(hf_name)
        self.mae.eval()
        for p in self.mae.parameters():
            p.requires_grad = False

        vit_cfg = self.mae.config
        self.encoder_dim = vit_cfg.hidden_size
        self.num_patches_1d = self.img_size // self.patch_size
        self.num_patches = self.num_patches_1d * self.num_patches_1d
        self.patch_dim = (self.patch_size ** 2) * 3
        self.norm_pix_loss = getattr(vit_cfg, "norm_pix_loss", True)
        
        print(f"[HF Scorer] image={self.img_size}, patch={self.patch_size}, L={self.num_patches}, "
              f"D={self.encoder_dim}, norm_pix_loss={self.norm_pix_loss}")

        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        self.register_buffer("dn_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("dn_std", torch.tensor(std).view(1, 3, 1, 1))

    def _guess_hf_name_from_config(self, timm_like: str) -> str:
        name = (timm_like or "").lower()
        if "huge" in name or "patch14_224" in name:
            return "facebook/vit-mae-huge"
        if "large" in name or "patch16_224" in name:
            return "facebook/vit-mae-large"
        return "facebook/vit-mae-base"

    @torch.no_grad()
    def _denorm_to_01(self, x):
        return torch.clamp(x * self.dn_std + self.dn_mean, 0.0, 1.0)

    @torch.no_grad()
    def _patchify(self, imgs):
        p = self.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(imgs.shape[0], h * w, p**2 * 3)
        return x  # [N, L, patch_dim]

    @torch.no_grad()
    def _normalize_patches_for_loss(self, patches):
        if self.norm_pix_loss:
            mean = patches.mean(dim=-1, keepdim=True)
            var = patches.var(dim=-1, keepdim=True, unbiased=False)
            patches = (patches - mean) / (var + 1e-6).sqrt()
        return patches

    @torch.no_grad()
    def _encode_cls(self, x01):
        out = self.mae.vit(pixel_values=x01, return_dict=True)
        return out.last_hidden_state[:, 0]  # [N, D]

    @torch.no_grad()
    def _make_bool_mask(self, batch, L, ratio, device, seed: Optional[int] = None):
        g = torch.Generator(device=device)
        if seed is not None:
            g.manual_seed(seed)
        masks = []
        for _ in range(batch):
            perm = torch.randperm(L, generator=g, device=device)
            m = torch.zeros(L, dtype=torch.bool, device=device)
            m[perm[:int(L * ratio)]] = True  # True = masked
            masks.append(m)
        return torch.stack(masks, dim=0)  # [N, L], bool

    @torch.no_grad()
    @torch._dynamo.disable
    def _recon_masked_hf(self, x01, mask_ratio: Optional[float] = None, seed: Optional[int] = None):
        if mask_ratio is None:
            mask_ratio = self.mask_ratio

        old_ratio = getattr(self.mae.config, "mask_ratio", None)
        self.mae.config.mask_ratio = float(mask_ratio)

        out = self.mae(pixel_values=x01, return_dict=True)
        # pred: [N,L,P], mask: [N,L] (True = masked)
        pred = out.logits
        used_mask = getattr(out, "mask", None)
        
        if used_mask is None:
            N = x01.size(0)
            L = pred.shape[1]
            used_mask = self._make_bool_mask(N, L, mask_ratio, x01.device, seed=seed)
        
        if old_ratio is not None:
            self.mae.config.mask_ratio = old_ratio
            
        return pred, used_mask

    def gaussian_nll_masked(self, orig_patches, rec_patches, mask):
        """
        Conditional diagonal-Gaussian NLL of reconstructed masked patches
        NLL ≈ mean_d ( ((x - mu)/std)^2 + 2*log(std) ), masked-only
        """
        N, L, Dp = orig_patches.shape
        device = orig_patches.device
        visible = (mask == 0.0)
        nll_list = []

        for i in range(N):
            vis_idx = visible[i]
            if vis_idx.sum() < 2:
                err = (orig_patches[i] - rec_patches[i]) ** 2
                nll_full = err.mean(dim=1)
                nll_list.append(nll_full[~vis_idx])
                continue

            vis = orig_patches[i][vis_idx]  # [Lv, Dp]
            mu = vis.mean(dim=0)  # [Dp]
            var = vis.var(dim=0, unbiased=False) + self.eps
            std = var.sqrt()

            masked_idx = ~vis_idx
            rec_m = rec_patches[i][masked_idx]  # [Lm, Dp]

            z = (rec_m - mu) / std
            nll = (z ** 2).mean(dim=1) + 2.0 * torch.log(std).mean()
            nll_list.append(nll)

        # pad ragged to [N, Lm_max]
        max_len = max((t.shape[0] for t in nll_list), default=0)
        if max_len == 0:
            return torch.empty(N, 0, device=device)

        out = torch.full((N, max_len), float('nan'), device=device)
        for i, t in enumerate(nll_list):
            out[i, :t.shape[0]] = t

        return out

    @torch.no_grad()
    def score_once(self, x):
        x01 = self._denorm_to_01(x)
        
        patches = self._patchify(x01)  # [N, L, Dp]
        patches = self._normalize_patches_for_loss(patches)
        
        pred, used_mask = self._recon_masked_hf(x01, mask_ratio=self.mask_ratio, seed=None)
        
        mask_float = used_mask.float()
        nll_masked = self.gaussian_nll_masked(patches, pred, mask_float)  # [N, Lm_padded]

        # S1: mean NLL over masked patches
        s1 = torch.nanmean(nll_masked, dim=1)  # [N]

        # S2: max - min over masked patches
        if nll_masked.shape[1] == 0:
            return s1, torch.full_like(s1, torch.nan)
        missing = nll_masked.isnan()
        maxv = nll_masked.masked_fill(missing, -torch.inf).amax(dim=1)
        minv = nll_masked.masked_fill(missing, torch.inf).amin(dim=1)
        s2 = (maxv - minv).masked_fill(missing.all(dim=1), torch.nan)

        return s1, s2

    @torch.no_grad()
    def score(self, x):
        # average S1/S2 over several base masks for stability
        s1_list, s2_list = [], []
        for _ in range(self.num_masks_base):
            s1, s2 = self.score_once(x)
            s1_list.append(s1)
            s2_list.append(s2)

        s1 = torch.stack(s1_list).mean(dim=0)  # [N]
        s2 = torch.stack(s2_list).mean(dim=0)  # [N]

        if self.num_masks_s3 > 0:
            deltas = []
            for _ in range(self.num_masks_s3):
                s1_alt, _ = self.score_once(x)  # alternative mask pattern
                deltas.append(s1_alt - s1)
            s3 = torch.stack(deltas).mean(dim=0)  # [N]
        else:
            s3 = torch.zeros_like(s1)

        return s1, s2, s3
