import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DataParallel, DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
import os
import argparse
from pathlib import Path
import time
from collections import defaultdict
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from tqdm import tqdm
import random
import importlib.util
import sys

try:
    import neptune
    NEPTUNE_AVAILABLE = True
    print(" Neptune available")
except ImportError:
    NEPTUNE_AVAILABLE = False
    print(" Neptune not available - install with: pip install neptune")

from dataset import AIDetectionDataset
from model import MAEBasedDetector

def load_config_from_file(config_path):
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    module_name = config_path.stem
    
    spec = importlib.util.spec_from_file_location(module_name, config_path)
    config_module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = config_module
    spec.loader.exec_module(config_module)
    
    if not hasattr(config_module, 'Config'):
        raise AttributeError(f"Config class not found in {config_path}")
    
    print(f" Loaded config from: {config_path}")
    return config_module.Config

def setup_ddp(rank, world_size, backend='nccl', local_gpu_id=None):
    os.environ['MASTER_ADDR'] = 'localhost'
    # allow several DDP jobs on one machine (each arm needs its own rendezvous port)
    os.environ['MASTER_PORT'] = os.environ.get('CINEMAE_MASTER_PORT', '29535')
    dist.init_process_group(backend, rank=rank, world_size=world_size)
    if torch.cuda.is_available():
        target_gpu = local_gpu_id if local_gpu_id is not None else rank
        torch.cuda.set_device(target_gpu)

def cleanup_ddp():
    dist.destroy_process_group()

def get_model_core(m):
    return m.module if hasattr(m, 'module') else m

def fusion_text_from_model(model):
    core = get_model_core(model)
    if getattr(core, 'use_late_fusion', False):
        return 'late'
    mode = getattr(core, 'fusion_mode', 'concat')
    return f'early-{mode}'

def print_flush(msg, rank):
    if rank == 0:
        print(msg, flush=True)

def parse_gpu_ids(gpu_string):
    if not gpu_string:
        return []
    parts = [p.strip() for p in gpu_string.split(',')]
    ids = []
    for part in parts:
        if not part:
            continue
        try:
            ids.append(int(part))
        except ValueError:
            raise ValueError(f"Invalid GPU id: {part}")
    return ids

class MultiGPUTrainer:
    def __init__(
        self,
        config,
        rank=0,
        world_size=1,
        use_multi_gpu=False,
        multi_gpu_method='DDP',
        neptune_run=None,
        resume_path=None,
        gpu_ids=None
    ):
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.is_master = (rank == 0)
        self.use_multi_gpu = use_multi_gpu
        self.multi_gpu_method = multi_gpu_method
        self.neptune_run = neptune_run
        self.resume_path = resume_path
        self.gpu_ids = gpu_ids or []
        self.local_gpu_id = None
        
        if torch.cuda.is_available():
            if use_multi_gpu and multi_gpu_method == 'DDP':
                if self.gpu_ids and len(self.gpu_ids) > rank:
                    self.local_gpu_id = self.gpu_ids[rank]
                else:
                    self.local_gpu_id = rank
            else:
                if self.gpu_ids:
                    self.local_gpu_id = self.gpu_ids[0]
                else:
                    self.local_gpu_id = torch.cuda.current_device()
            self.device = torch.device(f'cuda:{self.local_gpu_id}')
            torch.cuda.set_device(self.local_gpu_id)
        else:
            self.device = torch.device('cpu')
        
        device_msg = f" Using device: {self.device}"
        if self.local_gpu_id is not None:
            device_msg += f" (GPU {self.local_gpu_id})"
        print_flush(device_msg, self.rank)
        print_flush(f" Multi-GPU: {use_multi_gpu}, Method: {multi_gpu_method}", self.rank)
        print_flush(f" World size: {world_size}, Rank: {rank}", self.rank)
        
        if self.is_master:
            Path(config.LOG_DIR).mkdir(exist_ok=True)
        
        self.model = MAEBasedDetector(config).to(self.device)
        print_flush(" Model created and moved to device.", self.rank)
        
        if self.config.USE_COMPILE and hasattr(torch, 'compile'):
            print_flush(" Applying torch.compile to the model...", self.rank)
            self.model = torch.compile(self.model, mode='max-autotune')
        
        if use_multi_gpu:
            if multi_gpu_method == 'DP':
                if torch.cuda.device_count() > 1:
                    dp_gpu_ids = self.gpu_ids if self.gpu_ids else list(range(torch.cuda.device_count()))
                    self.model = DataParallel(self.model, device_ids=dp_gpu_ids)
                    print_flush(f" Using DataParallel on GPUs: {dp_gpu_ids}", self.rank)
            elif multi_gpu_method == 'DDP':
                ddp_device_id = self.local_gpu_id if self.local_gpu_id is not None else rank
                self.model = DDP(self.model, device_ids=[ddp_device_id], output_device=ddp_device_id, find_unused_parameters=True)
                print_flush(f" Using DistributedDataParallel on GPU {ddp_device_id}", self.rank)
        
        effective_lr = config.LEARNING_RATE
        if use_multi_gpu:
            effective_lr = config.LEARNING_RATE * world_size
            print_flush(f" Scaled learning rate: {effective_lr}", self.rank)
        
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=effective_lr)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=config.NUM_EPOCHS)
        
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.config.USE_AMP)
        
        self.best_val_acc = 0.0
        self.start_epoch = 0
        self.train_losses, self.val_losses = [], []
        self.train_accs, self.val_accs = [], []
        self.domain_performance = defaultdict(list)
        
        self._maybe_load_checkpoint()

    def _maybe_load_checkpoint(self):
        if not self.resume_path:
            return
        
        checkpoint_path = Path(self.resume_path)
        if not checkpoint_path.exists():
            if self.is_master:
                print_flush(f"️ Resume checkpoint not found: {checkpoint_path}", self.rank)
            return
        
        if self.is_master:
            print_flush(f" Resuming from checkpoint: {checkpoint_path}", self.rank)
        
        load_kwargs = {'map_location': self.device}
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        except TypeError:
            checkpoint = torch.load(checkpoint_path, **load_kwargs)
        
        model_to_load = get_model_core(self.model)
        model_to_load.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.start_epoch = checkpoint.get('epoch', -1) + 1
        self.best_val_acc = checkpoint.get('val_acc', self.best_val_acc)
        domain_history = checkpoint.get('domain_performance', {})
        if isinstance(domain_history, dict):
            self.domain_performance = defaultdict(list, domain_history)
        
        if self.is_master:
            print_flush(f" Checkpoint loaded (epoch {self.start_epoch}, best acc {self.best_val_acc:.2f}%)", self.rank)
    
    def create_dataloaders(self):
        # Use separate train/val transforms if config provides get_train_transforms
        train_transform = (
            self.config.get_train_transforms()
            if hasattr(self.config, 'get_train_transforms')
            else self.config.get_transforms()
        )
        val_transform = self.config.get_transforms()
        cache_dir = Path(self.config.LOG_DIR) / 'dataset_cache'

        train_dataset = AIDetectionDataset(
            domains=self.config.TRAIN_DOMAINS,
            split='train',
            transform=train_transform,
            cache_dir=cache_dir
        )
        
        val_dataset_full = AIDetectionDataset(
            domains=self.config.TEST_DOMAINS,
            split='val',
            transform=val_transform,
            cache_dir=cache_dir
        )
        
        val_size = len(val_dataset_full)
        subset_size = max(1, int(val_size * 0.05))
        
        random.seed(42)  # Reproducibility
        indices = list(range(val_size))
        random.shuffle(indices)
        subset_indices = indices[:subset_size]
        
        val_dataset = Subset(val_dataset_full, subset_indices)
        
        if self.is_master:
            print_flush(f" Validation dataset: {val_size} samples  {subset_size} samples (5%)", self.rank)
        
        train_sampler = DistributedSampler(
            train_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=True
        ) if self.use_multi_gpu and self.multi_gpu_method == 'DDP' else None
        
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False
        ) if self.use_multi_gpu and self.multi_gpu_method == 'DDP' else None
        
        batch_size = self.config.BATCH_SIZE
        if self.use_multi_gpu and self.multi_gpu_method == 'DP':
            batch_size = self.config.BATCH_SIZE * torch.cuda.device_count()
        
        use_persistent_workers = False
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=torch.cuda.is_available() and getattr(self.config, 'PIN_MEMORY', True),
            persistent_workers=use_persistent_workers
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=self.config.NUM_WORKERS,
            pin_memory=torch.cuda.is_available() and getattr(self.config, 'PIN_MEMORY', True),
            persistent_workers=use_persistent_workers
        )
        
        return train_loader, val_loader, val_dataset, train_sampler
    
    def create_domain_loaders(self):
        transform = self.config.get_transforms()  # always val/clean transform
        cache_dir = Path(self.config.LOG_DIR) / 'dataset_cache'
        domain_loaders = {}
        use_persistent_workers = False
        
        for domain in self.config.TEST_DOMAINS:
            domain_dataset = AIDetectionDataset(
                domains=[domain],
                split='val',
                transform=transform,
                cache_dir=cache_dir
            )
            
            domain_size = len(domain_dataset)
            if domain_size == 0:
                continue

            # Per-domain validation is REPORTING ONLY (best-checkpoint selection uses
            # self.validate(val_loader)), so it can be subsampled to cut epoch time.
            # DOMAIN_VAL_SUBSET: None/0 = use all (default, unchanged behaviour);
            # a float in (0,1] = fraction; an int > 1 = absolute count.
            dv = getattr(self.config, 'DOMAIN_VAL_SUBSET', None)
            if dv:
                keep = int(domain_size * dv) if dv <= 1 else int(dv)
                keep = max(1, min(keep, domain_size))
                if keep < domain_size:
                    idx = torch.linspace(0, domain_size - 1, keep).long().tolist()
                    domain_dataset = Subset(domain_dataset, idx)
                    domain_size = keep

            if self.is_master:
                print_flush(f" Domain [{domain['name']}]: using {domain_size} validation samples", self.rank)
            
            domain_sampler = DistributedSampler(
                domain_dataset, num_replicas=self.world_size, rank=self.rank, shuffle=False
            ) if self.use_multi_gpu and self.multi_gpu_method == 'DDP' else None
            
            domain_loader = DataLoader(
                domain_dataset,
                batch_size=self.config.BATCH_SIZE,
                shuffle=False,
                sampler=domain_sampler,
                num_workers=self.config.NUM_WORKERS,
                pin_memory=torch.cuda.is_available() and getattr(self.config, 'PIN_MEMORY', True),
                persistent_workers=use_persistent_workers
            )
            
            domain_loaders[domain['name']] = domain_loader
        
        return domain_loaders
    
    def train_epoch(self, train_loader, train_sampler, epoch):
        self.model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        fusion_txt = fusion_text_from_model(self.model)
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config.NUM_EPOCHS} Train (fusion={fusion_txt})', leave=True, dynamic_ncols=True) if self.is_master else train_loader
        
        total_loss, total_correct, total_samples = 0.0, 0, 0
        all_s1, all_s2, all_s3 = [], [], []
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device, non_blocking=True)
            labels_f = labels.to(self.device, non_blocking=True).float().unsqueeze(1)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast('cuda', enabled=self.config.USE_AMP):
                logits, nll_features = self.model(images)
                loss = self.criterion(logits, labels_f)
            
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            with torch.no_grad():
                pred = (torch.sigmoid(logits.squeeze(1)) > 0.5).long()
                correct = (pred == labels.to(self.device)).sum().item()
                bs = labels.size(0)
            
            if nll_features is not None and len(nll_features) == 3:
                all_s1.extend(nll_features[0].cpu().numpy())
                all_s2.extend(nll_features[1].cpu().numpy())
                all_s3.extend(nll_features[2].cpu().numpy())
            
            total_loss += loss.item() * bs
            total_correct += correct
            total_samples += bs
            
            if self.is_master:
                lr_val = self.optimizer.param_groups[0]['lr']
                pbar.set_postfix({
                    'Loss': f'{total_loss/total_samples:.4f}',
                    'Acc': f'{100.0*total_correct/total_samples:.2f}%',
                    'LR': f'{lr_val:.6f}'
                })
        
        if self.is_master and hasattr(pbar, 'close'):
            pbar.close()
        
        if self.use_multi_gpu and self.multi_gpu_method == 'DDP':
            metrics = torch.tensor([total_loss, total_correct, total_samples], device=self.device)
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            total_loss, total_correct, total_samples = metrics[0].item(), metrics[1].item(), metrics[2].item()
        
        avg_loss = total_loss / max(total_samples, 1)
        acc = 100.0 * total_correct / max(total_samples, 1)
        
        if self.is_master and self.neptune_run and all_s1:
            s1_mean, s1_std = np.mean(all_s1), np.std(all_s1)
            s2_mean, s2_std = np.mean(all_s2), np.std(all_s2)
            s3_mean, s3_std = np.mean(all_s3), np.std(all_s3)
            self.neptune_run[f'train/epoch/s1_mean'] = s1_mean
            self.neptune_run[f'train/epoch/s1_std'] = s1_std
            self.neptune_run[f'train/epoch/s2_mean'] = s2_mean
            self.neptune_run[f'train/epoch/s2_std'] = s2_std
            self.neptune_run[f'train/epoch/s3_mean'] = s3_mean
            self.neptune_run[f'train/epoch/s3_std'] = s3_std
        
        return avg_loss, acc
    
    def validate(self, val_loader):
        self.model.eval()
        fusion_txt = fusion_text_from_model(self.model)
        pbar = tqdm(val_loader, desc=f'Validation (fusion={fusion_txt})', leave=True, dynamic_ncols=True) if self.is_master else val_loader
        
        total_loss, total_correct, total_samples = 0.0, 0, 0
        all_predictions, all_labels, all_logits = [], [], []
        
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(pbar):
                images = images.to(self.device, non_blocking=True)
                labels_f = labels.to(self.device, non_blocking=True).float().unsqueeze(1)
                
                with torch.amp.autocast('cuda', enabled=self.config.USE_AMP):
                    logits, _ = self.model(images)
                    loss = self.criterion(logits, labels_f)
                
                pred = (torch.sigmoid(logits.squeeze(1)) > 0.5).long()
                correct = (pred == labels.to(self.device)).sum().item()
                bs = labels.size(0)
                
                total_loss += loss.item() * bs
                total_correct += correct
                total_samples += bs
                
                all_predictions.extend(pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_logits.extend(torch.sigmoid(logits.squeeze(1)).cpu().numpy())
                
                if self.is_master:
                    pbar.set_postfix({
                        'Loss': f'{total_loss/total_samples:.4f}',
                        'Acc': f'{100.0*total_correct/total_samples:.2f}%'
                    })
        
        if self.is_master and hasattr(pbar, 'close'):
            pbar.close()
        
        if self.use_multi_gpu and self.multi_gpu_method == 'DDP':
            metrics = torch.tensor([total_loss, total_correct, total_samples], device=self.device)
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            total_loss, total_correct, total_samples = metrics[0].item(), metrics[1].item(), metrics[2].item()
        
        avg_loss = total_loss / max(total_samples, 1)
        acc = 100.0 * total_correct / max(total_samples, 1)
        
        auc = 0.0
        if self.is_master and len(set(all_labels)) > 1:
            try:
                auc = roc_auc_score(all_labels, all_logits) * 100
            except:
                auc = 0.0
        
        return avg_loss, acc, auc
    
    def validate_per_domain(self, domain_loaders, epoch):
        """All ranks must participate due to DistributedSampler, but only master logs."""
        self.model.eval()
        domain_results = {}
        fusion_txt = fusion_text_from_model(self.model)

        if self.is_master:
            print_flush(f"\n{'='*80}\n Domain-wise Validation Results (Unseen Test Domains)\n{'='*80}", self.rank)

        with torch.no_grad():
            for domain_name, domain_loader in domain_loaders.items():
                # Only master shows progress bar
                if self.is_master:
                    pbar = tqdm(domain_loader, desc=f'Validating {domain_name} (fusion={fusion_txt})', leave=False, dynamic_ncols=True)
                else:
                    pbar = domain_loader

                local_correct = 0
                local_total = 0
                all_predictions_list, all_labels_list, all_logits_list = [], [], []
                all_s1, all_s2, all_s3 = [], [], []

                for images, labels in pbar:
                    images = images.to(self.device, non_blocking=True)

                    with torch.amp.autocast('cuda', enabled=self.config.USE_AMP):
                        logits, nll_features = self.model(images)

                    preds = (torch.sigmoid(logits.squeeze(1)) > 0.5).long()
                    probs = torch.sigmoid(logits.squeeze(1))

                    # Track local metrics for all_reduce
                    local_correct += (preds.cpu() == labels).sum().item()
                    local_total += labels.size(0)

                    all_predictions_list.append(preds.cpu())
                    all_labels_list.append(labels.cpu())
                    all_logits_list.append(probs.cpu())

                    if nll_features is not None and len(nll_features) == 3:
                        all_s1.extend(nll_features[0].cpu().numpy())
                        all_s2.extend(nll_features[1].cpu().numpy())
                        all_s3.extend(nll_features[2].cpu().numpy())

                if self.is_master and hasattr(pbar, 'close'):
                    pbar.close()

                # Aggregate metrics across all ranks
                if self.use_multi_gpu and self.multi_gpu_method == 'DDP':
                    metrics = torch.tensor([local_correct, local_total], dtype=torch.float64, device=self.device)
                    dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
                    domain_correct = int(metrics[0].item())
                    domain_total = int(metrics[1].item())
                else:
                    domain_correct = local_correct
                    domain_total = local_total

                # Only master computes detailed metrics and logs
                if self.is_master:
                    all_predictions = torch.cat(all_predictions_list, dim=0).numpy()
                    all_labels = torch.cat(all_labels_list, dim=0).numpy()
                    all_logits = torch.cat(all_logits_list, dim=0).numpy()

                    domain_acc = 100.0 * domain_correct / max(domain_total, 1)
                    precision = precision_score(all_labels, all_predictions, average='binary', zero_division=0) * 100
                    recall = recall_score(all_labels, all_predictions, average='binary', zero_division=0) * 100
                    f1 = f1_score(all_labels, all_predictions, average='binary', zero_division=0) * 100

                    auc = 0.0
                    if len(set(all_labels)) > 1:
                        try:
                            auc = roc_auc_score(all_labels, all_logits) * 100
                        except:
                            auc = 0.0

                    print(f"{domain_name:>20s} | Acc:{domain_acc:6.2f}% | AUC:{auc:6.2f}% | Precision:{precision:6.2f}% | Recall:{recall:6.2f}% | F1:{f1:6.2f}% | Samples:{domain_total:4d}")

                    if self.neptune_run:
                        self.neptune_run[f'val/domain/{domain_name}/accuracy'] = domain_acc
                        self.neptune_run[f'val/domain/{domain_name}/precision'] = precision
                        self.neptune_run[f'val/domain/{domain_name}/recall'] = recall
                        self.neptune_run[f'val/domain/{domain_name}/f1'] = f1
                        self.neptune_run[f'val/domain/{domain_name}/auc'] = auc
                        self.neptune_run[f'val/domain/{domain_name}/samples'] = domain_total

                        if all_s1:
                            s1_mean, s1_std = np.mean(all_s1), np.std(all_s1)
                            s2_mean, s2_std = np.mean(all_s2), np.std(all_s2)
                            s3_mean, s3_std = np.mean(all_s3), np.std(all_s3)
                            self.neptune_run[f'val/domain/{domain_name}/s1_mean'] = s1_mean
                            self.neptune_run[f'val/domain/{domain_name}/s1_std'] = s1_std
                            self.neptune_run[f'val/domain/{domain_name}/s2_mean'] = s2_mean
                            self.neptune_run[f'val/domain/{domain_name}/s2_std'] = s2_std
                            self.neptune_run[f'val/domain/{domain_name}/s3_mean'] = s3_mean
                            self.neptune_run[f'val/domain/{domain_name}/s3_std'] = s3_std

                    self.domain_performance[domain_name].append(domain_acc)
                    domain_results[domain_name] = {
                        'accuracy': domain_acc,
                        'precision': precision,
                        'recall': recall,
                        'f1': f1,
                        'auc': auc,
                        'total_samples': domain_total
                    }

                # Sync all ranks after each domain
                if self.use_multi_gpu and self.multi_gpu_method == 'DDP':
                    dist.barrier()

        if self.is_master:
            print_flush('='*80, self.rank)
        return domain_results
    
    def save_checkpoint(self, epoch, val_acc, is_best=False):
        if not self.is_master:
            return
        
        model_to_save = get_model_core(self.model)
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_to_save.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_acc': val_acc,
            'config': self.config,
            'domain_performance': dict(self.domain_performance)
        }
        
        if is_best:
            torch.save(checkpoint, self.config.CHECKPOINT_PATH)
            print_flush(f" Saved best model with val_acc={val_acc:.2f}%", self.rank)
    
    def train(self):
        print_flush(" Starting training...", self.rank)
        
        if self.is_master:
            self.config.print_analysis_summary()
        
        start_time = time.time()
        
        train_loader, val_loader, _, train_sampler = self.create_dataloaders()
        domain_loaders = self.create_domain_loaders()
        
        print_flush(f" Training on {len(train_loader.dataset)} samples", self.rank)
        print_flush(f" Validating on {len(val_loader.dataset)} samples (5% of UNSEEN domains)", self.rank)
        
        epoch_iter = range(self.start_epoch, self.config.NUM_EPOCHS)
        epoch_pbar = tqdm(
            epoch_iter,
            desc='Training Progress',
            unit='epoch',
            initial=self.start_epoch,
            total=self.config.NUM_EPOCHS
        ) if self.is_master else epoch_iter
        
        if self.start_epoch >= self.config.NUM_EPOCHS and self.is_master:
            print_flush(" All epochs already completed according to checkpoint. Skipping training loop.", self.rank)
        
        for epoch in epoch_pbar:
            if self.is_master:
                print(f"\n{'='*80}\n--- ALL!! Epoch {epoch+1}/{self.config.NUM_EPOCHS} ---")
            
            train_loss, train_acc = self.train_epoch(train_loader, train_sampler, epoch)
            val_loss, val_acc, val_auc = self.validate(val_loader)

            # All ranks must call validate_per_domain due to DistributedSampler
            domain_results = self.validate_per_domain(domain_loaders, epoch)

            # Sync all ranks before moving to next epoch
            if self.use_multi_gpu and self.multi_gpu_method == 'DDP':
                dist.barrier()

            self.scheduler.step()
            
            if self.is_master and self.neptune_run:
                self.neptune_run['train/loss'] = train_loss
                self.neptune_run['train/accuracy'] = train_acc
                self.neptune_run['val/loss'] = val_loss
                self.neptune_run['val/accuracy'] = val_acc
                self.neptune_run['val/auc'] = val_auc
                self.neptune_run['train/learning_rate'] = self.optimizer.param_groups[0]['lr']
                self.neptune_run['train/epoch'] = epoch
            
            if self.is_master:
                if hasattr(epoch_pbar, 'set_postfix'):
                    epoch_pbar.set_postfix({
                        'TrainLoss': f'{train_loss:.4f}',
                        'TrainAcc': f'{train_acc:.2f}%',
                        'ValLoss': f'{val_loss:.4f}',
                        'ValAcc': f'{val_acc:.2f}%',
                        'ValAUC': f'{val_auc:.2f}%',
                        'BestAcc': f'{self.best_val_acc:.2f}%'
                    })
                
                print_flush(f" Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%", self.rank)
                print_flush(f" Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, AUC: {val_auc:.2f}%", self.rank)
                
                if val_acc > self.best_val_acc:
                    self.best_val_acc = val_acc
                    self.save_checkpoint(epoch, val_acc, is_best=True)
                    
                    if self.neptune_run:
                        self.neptune_run['best/accuracy'] = val_acc
                        self.neptune_run['best/epoch'] = epoch
        
        if self.is_master and hasattr(epoch_pbar, 'close'):
            epoch_pbar.close()
        
        if self.is_master:
            training_time = time.time() - start_time
            print_flush(f" Training completed in {training_time/3600:.2f} hours", self.rank)
            print_flush(f" Best validation accuracy: {self.best_val_acc:.2f}%", self.rank)
            
            if self.neptune_run:
                self.neptune_run['summary/training_time_hours'] = training_time/3600
                self.neptune_run['summary/best_accuracy'] = self.best_val_acc
                self.neptune_run['summary/total_epochs'] = self.config.NUM_EPOCHS
        
        return self.model

def run_ddp(rank, world_size, config, use_multi_gpu, multi_gpu_method, neptune_run, resume_path=None, gpu_ids=None):
    local_gpu = None
    if gpu_ids and len(gpu_ids) > rank:
        local_gpu = gpu_ids[rank]
    setup_ddp(rank, world_size, 'nccl', local_gpu)
    try:
        trainer = MultiGPUTrainer(
            config,
            rank,
            world_size,
            use_multi_gpu,
            multi_gpu_method,
            neptune_run,
            resume_path=resume_path,
            gpu_ids=gpu_ids
        )
        trainer.train()
    finally:
        cleanup_ddp()

def main():
    parser = argparse.ArgumentParser(description='MAE-based AI Detection Training')
    parser.add_argument('--config', type=str, default='config.py', help=' Path to config file (e.g., config.py, config_progan.py)')
    parser.add_argument('--multigpu', action='store_true', help='Enable multi-GPU training')
    parser.add_argument('--method', choices=['DP', 'dp', 'DDP'], default='DDP', help='Multi-GPU method')
    parser.add_argument('--gpus', type=str, default=None, help='Comma-separated GPU IDs')
    parser.add_argument('--neptune', action='store_true', help='Enable Neptune logging')
    parser.add_argument('--neptune-project', type=str, default=None, help='Neptune project name (overrides config)')
    parser.add_argument('--neptune-token', type=str, default=None, help='Neptune API token (overrides config)')
    parser.add_argument('--experiment-name', type=str, default=None, help='Experiment name (overrides config)')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint for resuming training')
    args = parser.parse_args()
    
    torch.manual_seed(42)
    
    ConfigClass = load_config_from_file(args.config)
    config = ConfigClass()
    
    print(f" Loaded config: {args.config}")
    
    available_gpus = torch.cuda.device_count()
    config_gpu_ids = getattr(config, 'GPU_IDS', None)
    if config_gpu_ids is None:
        config_gpu_ids = list(range(available_gpus))
    
    if args.gpus:
        requested_gpu_ids = parse_gpu_ids(args.gpus)
    else:
        requested_gpu_ids = list(config_gpu_ids)
    
    # Remove duplicates while preserving order
    seen = set()
    ordered_gpu_ids = []
    for gid in requested_gpu_ids:
        if gid not in seen:
            ordered_gpu_ids.append(gid)
            seen.add(gid)
    requested_gpu_ids = ordered_gpu_ids
    
    invalid_gpu_ids = [gid for gid in requested_gpu_ids if gid < 0 or gid >= available_gpus]
    if invalid_gpu_ids:
        raise ValueError(f"Invalid GPU IDs requested: {invalid_gpu_ids}. Available GPU count: {available_gpus}")
    
    if args.multigpu:
        gpu_id_list = requested_gpu_ids if requested_gpu_ids else list(range(available_gpus))
    else:
        if requested_gpu_ids:
            gpu_id_list = [requested_gpu_ids[0]]
        else:
            gpu_id_list = [0] if available_gpus > 0 else []
    
    gpu_count = len(gpu_id_list)
    
    print(f" Multi-GPU: {args.multigpu}")
    print(f" Method: {args.method}")
    if gpu_id_list:
        print(f" Active GPU IDs: {gpu_id_list}")
    else:
        print(" Running on CPU (no GPUs available)")
    
    if args.multigpu and args.method == 'DDP' and gpu_count > 1:
        if args.neptune:
            print("️  Neptune disabled for DDP training (pickle conflict)")
            print(" Use single-GPU training for Neptune logging")
        
        world_size = gpu_count
        print(f" Starting DDP training on {world_size} GPUs (Neptune disabled)")
        
        mp.spawn(
            run_ddp,
            args=(world_size, config, args.multigpu, args.method, None, args.resume, gpu_id_list),
            nprocs=world_size,
            join=True
        )
    else:
        if args.multigpu and gpu_count == 1:
            print("️  Multi-GPU requested but only 1 GPU available, switching to single-GPU")
        
        print(f" Starting single-GPU training")
        
        neptune_run = None
        if NEPTUNE_AVAILABLE and args.neptune:
            print(" Initializing Neptune for single-GPU training...")
            neptune_project = args.neptune_project or getattr(config, 'NEPTUNE_PROJECT', None)
            neptune_token = args.neptune_token or getattr(config, 'NEPTUNE_TOKEN', None)
            experiment_name = args.experiment_name or getattr(config, 'EXPERIMENT_NAME', 'Single-GPU-Training')
            
            if neptune_project and neptune_token:
                try:
                    neptune_run = neptune.init_run(
                        project=neptune_project,
                        api_token=neptune_token,
                        name=experiment_name,
                        tags=getattr(config, 'NEPTUNE_TAGS', ['MAE', 'AI-Detection', 'Single-GPU'])
                    )
                    print(" Neptune initialized for single-GPU training")
                    
                    try:
                        if os.path.exists(args.config):
                            neptune_run["source_code/config"].upload(args.config)
                            print(f" Uploaded {args.config} to Neptune")
                        
                        if os.path.exists('train.py'):
                            neptune_run["source_code/train"].upload("train.py")
                            print(" Uploaded train.py to Neptune")
                        
                        if os.path.exists('model.py'):
                            neptune_run["source_code/model"].upload("model.py")
                            print(" Uploaded model.py to Neptune")
                        
                        if os.path.exists('dataset.py'):
                            neptune_run["source_code/dataset"].upload("dataset.py")
                            print(" Uploaded dataset.py to Neptune")
                            
                    except Exception as e:
                        print(f"️  Failed to upload source files: {e}")
                    
                    try:
                        neptune_config = config.get_neptune_config()
                        for key, value in neptune_config.items():
                            neptune_run[key] = value
                        print(" Uploaded config parameters to Neptune")
                    except Exception as e:
                        print(f"️  Failed to upload config parameters: {e}")
                        
                except Exception as e:
                    print(f" Neptune initialization failed: {e}")
                    neptune_run = None
            else:
                print("️  Neptune configuration missing")
        elif not NEPTUNE_AVAILABLE and args.neptune:
            print(" Neptune not installed")
        elif not args.neptune:
            print("ℹ️  Neptune disabled (use --neptune to enable)")
        
        trainer = MultiGPUTrainer(
            config,
            use_multi_gpu=args.multigpu,
            multi_gpu_method=args.method,
            neptune_run=neptune_run,
            resume_path=args.resume,
            gpu_ids=gpu_id_list
        )
        trainer.train()
        
        if neptune_run:
            try:
                neptune_run.stop()
                print(" Neptune run stopped successfully")
            except Exception as e:
                print(f"️  Failed to stop Neptune run: {e}")
    
    print(" Training finished!")

if __name__ == '__main__':
    main()
