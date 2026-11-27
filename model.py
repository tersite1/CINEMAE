import torch
import torch.nn as nn
import torch.nn.functional as F
import torch._dynamo
from transformers import ViTMAEForPreTraining
from typing import Optional
import inspect

# =============================================================================
# =============================================================================
UNFREEZE_ENCODER = False
UNFREEZE_DECODER = False
MAE_MODEL_SIZE = 'huge'
# =============================================================================

# =============================================================================
# =============================================================================
class ConditionalGaussianNLLCalculator(nn.Module):
    def __init__(self, eps=1e-8, prediction_lambda=0.1, dstat_target='orig',
                 lcas_mode='full', zcomb_lambda=3.0, term_stats=None):
        super().__init__()
        self.eps = eps
        self.prediction_lambda = prediction_lambda
        # which terms of LCAS = D_stat + lambda*R are kept
        assert lcas_mode in ('full', 'dstat_only', 'resid_only', 'zcomb')
        self.lcas_mode = lcas_mode
        self.zcomb_lambda = zcomb_lambda
        # global per-patch stats for the standardised combination (measured on SD v1.4 train)
        ts = term_stats or {'mD': -1.0238, 'sD': 0.6931, 'mR': 0.0124, 'sR': 0.0217}
        self.term_stats = ts
        # 'recon' = paper Eq.5 (D_stat on reconstructed patch p_hat)
        # 'orig'  = legacy behaviour (D_stat on original masked patch)
        assert dstat_target in ('orig', 'recon')
        self.dstat_target = dstat_target

    def conditional_gaussian_nll_masked(self, orig_patches, rec_patches, mask):
        N, L, Dp = orig_patches.shape
        device = orig_patches.device
        visible = (mask == 0.0)
        
        s1_list = []
        s2_list = []
        
        for i in range(N):
            vis_idx = visible[i]
            masked_idx = ~vis_idx
            
            if vis_idx.sum() < 2 or masked_idx.sum() == 0:
                s1_list.append(torch.tensor(0.0, device=device))
                s2_list.append(torch.tensor(0.0, device=device))
                continue

            context_patches = orig_patches[i][vis_idx]
            target_patches = orig_patches[i][masked_idx]
            predicted_patches = rec_patches[i][masked_idx]
            
            mu_context = context_patches.mean(dim=0)
            sigma_context = context_patches.std(dim=0, unbiased=False) + self.eps
            sigma_context = torch.clamp(sigma_context, min=self.eps, max=10.0)
            
            # paper Eq.5 scores the RECONSTRUCTED patch; legacy code scored the original
            dstat_input = predicted_patches if self.dstat_target == 'recon' else target_patches
            z_target = (dstat_input - mu_context) / sigma_context
            z_target = torch.clamp(z_target, min=-8.0, max=8.0)
            
            nll_target = 0.5 * (z_target ** 2).mean(dim=1) + torch.log(sigma_context + self.eps).mean()
            prediction_error = ((predicted_patches - target_patches) ** 2).mean(dim=1)
            m = self.lcas_mode
            if m == 'full':
                final_nll = nll_target + self.prediction_lambda * prediction_error
            elif m == 'dstat_only':
                final_nll = nll_target
            elif m == 'resid_only':
                final_nll = prediction_error
            else:  # zcomb: standardise each term before adding
                ts = self.term_stats
                final_nll = ((nll_target - ts['mD']) / ts['sD']
                             + self.zcomb_lambda * (prediction_error - ts['mR']) / ts['sR'])
            final_nll = torch.clamp(final_nll, min=-20.0, max=100.0)
            
            if len(final_nll) == 0:
                s1_list.append(torch.tensor(0.0, device=device))
                s2_list.append(torch.tensor(0.0, device=device))
            else:
                s1_list.append(final_nll.max() - final_nll.min())
                s2_list.append(final_nll.mean())

        return torch.stack(s1_list), torch.stack(s2_list)

# =============================================================================
# =============================================================================
class GaussianNLLCalculator(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def gaussian_nll_masked(self, orig_patches, rec_patches, mask):
        N, L, Dp = orig_patches.shape
        device = orig_patches.device
        visible = (mask == 0.0)
        s1_list, s2_list = [], []
        
        for i in range(N):
            vis_idx = visible[i]
            if vis_idx.sum() < 2:
                err = (orig_patches[i] - rec_patches[i]) ** 2
                nll_full = err.mean(dim=1)
                masked_idx = ~vis_idx
                if masked_idx.sum() > 0:
                    masked_nll = nll_full[masked_idx]
                    s1_list.append(masked_nll.max() - masked_nll.min())
                    s2_list.append(masked_nll.mean())
                else:
                    s1_list.append(torch.tensor(0.0, device=device))
                    s2_list.append(torch.tensor(0.0, device=device))
                continue

            vis = orig_patches[i][vis_idx]
            mu = vis.mean(dim=0)
            var = vis.var(dim=0, unbiased=False) + self.eps
            std = var.sqrt()

            masked_idx = ~vis_idx
            if masked_idx.sum() > 0:
                rec_m = rec_patches[i][masked_idx]
                z = (rec_m - mu) / std
                nll = (z ** 2).mean(dim=1) + 2.0 * torch.log(std).mean()
                s1_list.append(nll.max() - nll.min())
                s2_list.append(nll.mean())
            else:
                s1_list.append(torch.tensor(0.0, device=device))
                s2_list.append(torch.tensor(0.0, device=device))

        return torch.stack(s1_list), torch.stack(s2_list)

SIZE_TO_HF_NAME = {
    "base": "facebook/vit-mae-base",
    "large": "facebook/vit-mae-large",
    "huge": "facebook/vit-mae-huge",
}

class MAEBasedDetector(nn.Module):
    def __init__(self, config, unfreeze_encoder=False, unfreeze_decoder=False, mae_model_size=None):
        super().__init__()
        self.config = config
        self.mask_ratio = config.MASK_RATIO
        self.num_perturbations = config.NUM_PERTURBATIONS
        self.use_late_fusion = config.USE_LATE_FUSION
        self.normalization_type = config.NORMALIZATION_TYPE
        self.nll_method = getattr(config, 'NLL_METHOD', 'conditional_gaussian').lower()
        # 0.75 reproduces the released checkpoints; 0.0 feeds the encoder the full image
        self.cls_mask_ratio = getattr(config, 'CLS_MASK_RATIO', 0.75)
        # USE_GLOBAL=False zeroes f_global while leaving masking, aggregation, fusion and
        self.use_global = getattr(config, 'USE_GLOBAL', True)
        # USE_ANOMALY=False zeroes the LCAS branch, leaving f_global alone: the
        # from-scratch global-only arm (distinct from zeroing s1/s2/s3 at inference)
        self.use_anomaly = getattr(config, 'USE_ANOMALY', True)
        # SHUFFLE_SCORES permutes (s1,s2,s3) ACROSS the batch, destroying the
        # image<->score correspondence while leaving the marginal distribution,
        # dimensionality and training budget identical. If the full model beats this
        # control, the gain is causally attributable to per-image contextual content
        # rather than to injecting a correctly-distributed stochastic signal.
        self.shuffle_scores = getattr(config, 'SHUFFLE_SCORES', False)
        self.fusion_mode = getattr(config, "FUSION_MODE", "concat").lower()
        assert self.fusion_mode in ["concat", "gate", "add", "both"]

        effective_size = mae_model_size or getattr(config, "MAE_MODEL_SIZE", None)
        hf_override = getattr(config, "MAE_MODEL_NAME", None)

        hf_name = None
        if isinstance(hf_override, str):
            lower_override = hf_override.lower()
            if lower_override in SIZE_TO_HF_NAME:
                effective_size = lower_override
            else:
                hf_name = hf_override

        if not hf_name:
            chosen_size = (effective_size or "large").lower()
            if chosen_size not in SIZE_TO_HF_NAME:
                raise ValueError(f"Unknown mae_model_size: {chosen_size}.")
            hf_name = SIZE_TO_HF_NAME[chosen_size]
        
        print(f"[HF] Loading ViTMAE: {hf_name}")
        self.reconstructor = ViTMAEForPreTraining.from_pretrained(hf_name)
        
        print(f"Setting requires_grad: encoder={unfreeze_encoder}, decoder={unfreeze_decoder}")
        for name, param in self.reconstructor.named_parameters():
            if 'vit.encoder' in name: param.requires_grad = unfreeze_encoder
            elif 'decoder' in name: param.requires_grad = unfreeze_decoder
            else: param.requires_grad = False
        
        if unfreeze_encoder or unfreeze_decoder: self.reconstructor.train()
        else: self.reconstructor.eval()

        vit_cfg = self.reconstructor.config
        self.encoder_dim = vit_cfg.hidden_size
        self.img_size = vit_cfg.image_size
        self.patch_size = vit_cfg.patch_size
        self.num_patches = (self.img_size // self.patch_size) ** 2
        self.patch_dim = (self.patch_size ** 2) * 3
        self.norm_pix_loss = getattr(vit_cfg, "norm_pix_loss", True)
        print(f"[HF] image={self.img_size}, patch={self.patch_size}, L={self.num_patches}, D={self.encoder_dim}, norm_pix_loss={self.norm_pix_loss}")

        if self.nll_method == 'conditional_gaussian':
            self.prediction_lambda = getattr(config, 'COND_GAUSS_PRED_LAMBDA', 0.1)
            self.dstat_target = getattr(config, 'DSTAT_TARGET', 'orig')
            self.lcas_mode = getattr(config, 'LCAS_MODE', 'full')
            self.zcomb_lambda = getattr(config, 'ZCOMB_LAMBDA', 3.0)
            self.nll_calculator = ConditionalGaussianNLLCalculator(
                eps=1e-8,
                prediction_lambda=self.prediction_lambda,
                dstat_target=self.dstat_target,
                lcas_mode=self.lcas_mode,
                zcomb_lambda=self.zcomb_lambda,
                term_stats=getattr(config, 'TERM_STATS', None)
            )
            print(f" Using True Conditional Gaussian NLL (ZED-inspired) | λ={self.prediction_lambda} "
                  f"| LCAS_MODE={self.lcas_mode}"
                  f"{f' (lambda2={self.zcomb_lambda})' if self.lcas_mode=='zcomb' else ''}"
                  f" | D_stat on '{self.dstat_target}' patch"
                  f"{' (paper Eq.5)' if self.dstat_target == 'recon' else ' (legacy)'}")
        else:
            self.nll_calculator = GaussianNLLCalculator(eps=1e-8)
            print(" Using Basic Gaussian NLL")

        print(f" Applying {self.normalization_type} normalization from config:")
        config.print_analysis_summary()

        self.register_buffer('s1_stats', torch.tensor([config.S1_STATS['mean'], config.S1_STATS['std']]))
        self.register_buffer('s2_stats', torch.tensor([config.S2_STATS['mean'], config.S2_STATS['std']]))
        self.register_buffer('s3_stats', torch.tensor([config.S3_STATS['mean'], config.S3_STATS['std']]))
        self.register_buffer('s1_percentiles', torch.tensor([config.S1_STATS['p25'], config.S1_STATS['p50'], config.S1_STATS['p75']]))
        self.register_buffer('s2_percentiles', torch.tensor([config.S2_STATS['p25'], config.S2_STATS['p50'], config.S2_STATS['p75']]))
        self.nll_clamp_min, self.nll_clamp_max = config.NLL_CLAMP_RANGE
        
        mean = getattr(config, "IMAGENET_MEAN", [0.485, 0.456, 0.406])
        std = getattr(config, "IMAGENET_STD", [0.229, 0.224, 0.225])
        self.register_buffer("dn_mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("dn_std", torch.tensor(std).view(1, 3, 1, 1))

        if self.normalization_type == 'robust': self.nll_normalize = self._robust_normalize
        elif self.normalization_type == 'log': self.nll_normalize = self._log_normalize
        elif self.normalization_type == 'layer':
            self.nll_norm = nn.LayerNorm(3)
            self.nll_normalize = self._layer_normalize
        else: self.nll_normalize = self._zscore_normalize

        self.mae_norm = nn.LayerNorm(self.encoder_dim)
        self.nll_ln = nn.LayerNorm(3)

        if self.use_late_fusion:
            print(" Using Late Fusion (logit mixing)")
            self.nll_classifier = nn.Sequential(nn.Linear(3, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
            self.mae_classifier = nn.Sequential(nn.Linear(self.encoder_dim, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1))
            self.fusion_weight = nn.Parameter(torch.tensor(0.7))
        else:
            print(f" Using Early Fusion: mode={self.fusion_mode}")
            self.nll_to_gate = nn.Sequential(nn.Linear(3, 256), nn.ReLU(inplace=True), nn.Linear(256, self.encoder_dim), nn.Sigmoid())
            self.nll_to_delta = nn.Sequential(nn.Linear(3, 256), nn.ReLU(inplace=True), nn.Linear(256, self.encoder_dim), nn.Tanh())
            self.delta_scale = nn.Parameter(torch.tensor(0.1))
            in_dim = (self.encoder_dim * 2 + 3) if self.fusion_mode == 'both' else (self.encoder_dim + 3)
            self.classifier = nn.Sequential(nn.Linear(in_dim, 1024), nn.ReLU(), nn.Dropout(0.2), nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 1))

    @torch.no_grad()
    def _denorm_to_01(self, x): return torch.clamp(x * self.dn_std + self.dn_mean, 0.0, 1.0)

    @torch.no_grad()
    def _patchify(self, imgs):
        p = self.patch_size
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = torch.einsum('nchpwq->nhwpqc', x)
        return x.reshape(imgs.shape[0], h * w, p**2 * 3)

    @torch.no_grad()
    def _normalize_patches_for_loss(self, patches):
        if self.norm_pix_loss:
            mean = patches.mean(dim=-1, keepdim=True)
            var = patches.var(dim=-1, keepdim=True, unbiased=False)
            return (patches - mean) / (var + 1e-6).sqrt()
        return patches

    def _encode_cls(self, x01):
        # The paper describes f_global as "the MAE encoder processes I"; HF ViTMAE masks
        # by default, so CLS_MASK_RATIO=0.0 makes the global branch see the full image.
        old = getattr(self.reconstructor.config, 'mask_ratio', None)
        self.reconstructor.config.mask_ratio = float(self.cls_mask_ratio)
        try:
            with torch.no_grad() if not self.reconstructor.training else torch.enable_grad():
                out = self.reconstructor.vit(pixel_values=x01, return_dict=True)
        finally:
            if old is not None:
                self.reconstructor.config.mask_ratio = old
        return out.last_hidden_state[:, 0]

    @torch.no_grad()
    def _make_bool_mask(self, batch, L, ratio, device, seed: Optional[int] = None):
        g = torch.Generator(device=device)
        if seed is not None: g.manual_seed(seed)
        masks = [torch.randperm(L, generator=g, device=device)[:int(L * ratio)] for _ in range(batch)]
        bool_masks = torch.zeros(batch, L, dtype=torch.bool, device=device)
        for i, p in enumerate(masks): bool_masks[i, p] = True
        return bool_masks

    @torch._dynamo.disable
    def _recon_masked_hf(self, x01, mask_ratio: Optional[float] = None, seed: Optional[int] = None):
        mask_ratio = mask_ratio or self.mask_ratio
        old_ratio = getattr(self.reconstructor.config, "mask_ratio", None)
        self.reconstructor.config.mask_ratio = float(mask_ratio)
        
        with torch.no_grad() if not self.reconstructor.training else torch.enable_grad():
            out = self.reconstructor(pixel_values=x01, return_dict=True)
            
        pred = out.logits
        used_mask = getattr(out, "mask", self._make_bool_mask(x01.size(0), pred.shape[1], mask_ratio, x01.device, seed=seed))
        
        if old_ratio is not None:
            self.reconstructor.config.mask_ratio = old_ratio
            
        return pred, used_mask

    @torch._dynamo.disable
    def _s123_from_hf_x01(self, x01):
        with torch.no_grad(): patches = self._normalize_patches_for_loss(self._patchify(x01))
        pred, used_m = self._recon_masked_hf(x01, mask_ratio=self.mask_ratio)
        
        if self.nll_method.startswith('cond'):
            s1, s2 = self.nll_calculator.conditional_gaussian_nll_masked(patches, pred.detach(), used_m.float())
        else:
            s1, s2 = self.nll_calculator.gaussian_nll_masked(patches, pred.detach(), used_m.float())

        s2_list = []
        for _ in range(self.num_perturbations):
            pred_k, used_mk = self._recon_masked_hf(x01, mask_ratio=self.mask_ratio)
            if self.nll_method.startswith('cond'):
                _, s2_k = self.nll_calculator.conditional_gaussian_nll_masked(patches, pred_k.detach(), used_mk.float())
            else:
                _, s2_k = self.nll_calculator.gaussian_nll_masked(patches, pred_k.detach(), used_mk.float())
            s2_list.append(s2_k)
            
        s3 = torch.zeros_like(s2) if not s2_list else (torch.stack(s2_list, dim=0) - s2).abs().mean(dim=0)
        return s1.detach(), s2.detach(), s3.detach()

    def _robust_normalize(self, B):
        s1, s2, s3 = B[:,0], B[:,1], B[:,2]; dev = B.device
        s1p, s2p, s3s = self.s1_percentiles.to(dev), self.s2_percentiles.to(dev), self.s3_stats.to(dev)
        s1n = (s1 - s1p[1]) / (s1p[2] - s1p[0] + 1e-8)
        s2n = (s2 - s2p[1]) / (s2p[2] - s2p[0] + 1e-8)
        s3n = torch.clamp((s3 - s3s[0]) / (s3s[1] + 1e-8), -5., 5.)
        return torch.stack([s1n, s2n, s3n], dim=1)

    def _log_normalize(self, B):
        s1,s2,s3=B[:,0],B[:,1],B[:,2]; dev=B.device
        s1s,s2s,s3s=self.s1_stats.to(dev), self.s2_stats.to(dev), self.s3_stats.to(dev)
        s1n = (torch.log(s1+1.) - torch.log(s1s[0]+1.)) / (torch.log(s1s[1]+1.)+1e-8)
        s2n = (torch.log(s2+1.) - torch.log(s2s[0]+1.)) / (torch.log(s2s[1]+1.)+1e-8)
        s3n = (torch.log(s3+1.) - torch.log(s3s[0]+1.)) / (torch.log(s3s[1]+1.)+1e-8)
        return torch.stack([s1n,s2n,s3n], dim=1)

    def _zscore_normalize(self, B):
        s1,s2,s3=B[:,0],B[:,1],B[:,2]; dev=B.device
        s1s,s2s,s3s=self.s1_stats.to(dev), self.s2_stats.to(dev), self.s3_stats.to(dev)
        s1n = (s1 - s1s[0]) / (s1s[1] + 1e-8)
        s2n = (s2 - s2s[0]) / (s2s[1] + 1e-8)
        s3n = (s3 - s3s[0]) / (s3s[1] + 1e-8)
        lo, hi = self.nll_clamp_min, self.nll_clamp_max
        return torch.stack([torch.clamp(s1n,lo,hi), torch.clamp(s2n,lo,hi), torch.clamp(s3n,lo,hi)], dim=1)

    def _layer_normalize(self, B): return self.nll_norm(B)

    def forward(self, x, args=None):
        with torch.no_grad():
            x01 = self._denorm_to_01(x)
            s1, s2, s3 = self._s123_from_hf_x01(x01)
            B = torch.stack([s1, s2, s3], dim=1).to(x.device)
            if self.shuffle_scores and B.size(0) > 1:
                B = B[torch.randperm(B.size(0), device=B.device)]
            A = self._encode_cls(x01).to(x.device)

        B.requires_grad_(True)
        A.requires_grad_(True)
        Bn = self.nll_ln(self.nll_normalize(B))
        
        if args:
            if getattr(args, 'disable_s1', False): Bn[:, 0] = 0.0
            if getattr(args, 'disable_s2', False): Bn[:, 1] = 0.0
            if getattr(args, 'disable_s3', False): Bn[:, 2] = 0.0

        if not self.use_anomaly:
            Bn = torch.zeros_like(Bn)
        An = self.mae_norm(A)
        if not self.use_global:
            An = torch.zeros_like(An)

        if self.use_late_fusion:
            nll_logit = self.nll_classifier(Bn)
            mae_logit = self.mae_classifier(An)
            alpha = torch.sigmoid(self.fusion_weight)
            return alpha * nll_logit + (1 - alpha) * mae_logit, B.detach()
        
        if self.fusion_mode == "concat": fused = torch.cat([An, Bn], dim=1)
        elif self.fusion_mode == "gate": fused = torch.cat([An * self.nll_to_gate(Bn), Bn], dim=1)
        elif self.fusion_mode == "add": fused = torch.cat([An + self.nll_to_delta(Bn) * self.delta_scale, Bn], dim=1)
        else: fused = torch.cat([An, An * self.nll_to_gate(Bn), Bn], dim=1)
        
        return self.classifier(fused), B.detach()

if __name__ == '__main__':
    class MockConfig:
        MASK_RATIO, NUM_PERTURBATIONS, USE_LATE_FUSION, NORMALIZATION_TYPE, NLL_METHOD, FUSION_MODE = 0.75, 1, False, 'zscore', 'conditional_gaussian', 'add'
        S1_STATS = {'mean': 0.1, 'std': 0.05, 'p25': 0.08, 'p50': 0.1, 'p75': 0.12}
        S2_STATS = {'mean': 0.2, 'std': 0.1, 'p25': 0.15, 'p50': 0.2, 'p75': 0.25}
        S3_STATS = {'mean': 0.01, 'std': 0.005}
        NLL_CLAMP_RANGE = (-5.0, 5.0)
        IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        def print_analysis_summary(self): print("Mock analysis summary printed.")
    
    class MockArgs: disable_s1, disable_s2, disable_s3 = False, True, False
    
    config, args = MockConfig(), MockArgs()
    print(f"--- Model Creation ---")
    model = MAEBasedDetector(config, unfreeze_encoder=False, unfreeze_decoder=False, mae_model_size=MAE_MODEL_SIZE)
    print("\n--- Forward Pass Test ---")
    try:
        logit, _ = model(torch.randn(2, 3, 224, 224), args=args)
        print(f"Forward Pass OK! Logit shape: {logit.shape}")
    except Exception as e:
        print(f"Forward Pass FAILED: {e}")
