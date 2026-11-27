"""GenImage per-generator evaluation (paper Table 1 reproduction).

Structure: {BASE}/{Generator}/{subdir}/val/{nature|ai}
  nature -> label 0 (real),  ai -> label 1 (fake)
"""
import os, io, json, argparse
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'max_split_size_mb:512')
from pathlib import Path

import torch, numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
from tqdm import tqdm
from model import MAEBasedDetector

Image.MAX_IMAGE_PIXELS = None
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.JPEG'}
BASE = Path('./data/genimage')

# paper Table 1 order
GENERATORS = {
    'Midjourney':   'Midjourney/imagenet_midjourney',
    'SD v1.4':      'stable_diffusion_v_1_4/imagenet_ai_0419_sdv4',
    'SD v1.5':      'stable_diffusion_v_1_5/imagenet_ai_0424_sdv5',
    'ADM':          'ADM/imagenet_ai_0508_adm',
    'GLIDE':        'glide/imagenet_glide',
    'Wukong':       'wukong/imagenet_ai_0424_wukong',
    'VQDM':         'VQDM/imagenet_ai_0419_vqdm',
    'BigGAN':       'BigGAN/imagenet_ai_0419_biggan',
}
PAPER = {'Midjourney':95.90,'SD v1.4':98.78,'SD v1.5':95.92,'ADM':96.07,
         'GLIDE':95.93,'Wukong':95.96,'VQDM':96.01,'BigGAN':95.90}

class FolderDataset(Dataset):
    def __init__(self, val_dir, transform, limit=None):
        self.transform = transform
        self.items = []
        for sub, lab in (('nature', 0), ('ai', 1)):
            d = Path(val_dir) / sub
            if not d.is_dir():
                print(f'!! missing {d}'); continue
            fs = sorted(p for p in d.iterdir() if p.suffix.lower() in
                        {e.lower() for e in IMG_EXTS})
            if limit: fs = fs[:limit]
            self.items += [(p, lab) for p in fs]
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, lab = self.items[i]
        try: img = Image.open(p).convert('RGB')
        except Exception as e:
            print(f'warn {p}: {e}'); img = Image.new('RGB', (224,224), 'white')
        return self.transform(img), lab

@torch.no_grad()
def evaluate(model, ds, device, bs, nw, desc, args=None):
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    labels, probs = [], []
    for imgs, gt in tqdm(dl, desc=desc, ncols=86):
        imgs = imgs.to(device, non_blocking=True)
        logits, _ = model(imgs, args=args)
        probs.extend(torch.sigmoid(logits.squeeze(1)).float().cpu().numpy().tolist())
        labels.extend(gt.numpy().tolist())
    labels, probs = np.array(labels), np.array(probs)
    preds = (probs > 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()
    return {
        'accuracy': float(accuracy_score(labels, preds)*100),
        'real_acc': float(tn/(tn+fp)*100) if tn+fp else None,
        'fake_acc': float(tp/(tp+fn)*100) if tp+fn else None,
        'auc': float(roc_auc_score(labels, probs)*100),
        'n_real': int(tn+fp), 'n_fake': int(fn+tp), 'total': int(len(labels)),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--nw', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None, help='images per class per generator')
    ap.add_argument('--out-dir', default='results_genimage')
    ap.add_argument('--disable-s1', action='store_true')
    ap.add_argument('--disable-s2', action='store_true')
    ap.add_argument('--disable-s3', action='store_true')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    cfg = ck['config']
    model = MAEBasedDetector(cfg, unfreeze_encoder=False, unfreeze_decoder=False)
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.to(dev).eval()
    tf = cfg.get_transforms()
    print(f'ckpt={a.checkpoint} epoch={ck.get("epoch")} val_acc={ck.get("val_acc")}')
    print(f'MAE={getattr(cfg,"MAE_MODEL_NAME","?")} fusion={getattr(cfg,"FUSION_MODE","?")} '
          f'lambda={getattr(cfg,"COND_GAUSS_PRED_LAMBDA","?")}\n')

    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'{Path(a.checkpoint).stem}{a.tag}__genimage.json'
    results = {}
    for name, rel in GENERATORS.items():
        ds = FolderDataset(BASE/rel/'val', tf, a.limit)
        if len(ds) == 0:
            print(f'skip {name}: empty'); continue
        r = evaluate(model, ds, dev, a.bs, a.nw, name, args=a)
        r['paper'] = PAPER.get(name)
        results[name] = r
        print(f"[GenImage] {name:<12} acc={r['accuracy']:6.2f}%  "
              f"(real {r['real_acc']:5.2f} / fake {r['fake_acc']:5.2f})  "
              f"AUC={r['auc']:5.2f}  paper={r['paper']}")
        json.dump(results, open(out_path, 'w'), indent=2)

    accs = [v['accuracy'] for v in results.values()]
    print(f"\nmAcc = {np.mean(accs):.2f}%  (paper 95.96%)  over {len(accs)} generators")
    json.dump(results, open(out_path, 'w'), indent=2)
    print('wrote', out_path)
    print('DONE')

if __name__ == '__main__':
    main()
