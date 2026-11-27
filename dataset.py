import torch
from torch.utils.data import Dataset
import random
from pathlib import Path
from PIL import Image
import pickle

class AIDetectionDataset(Dataset):
    
    def __init__(self, domains, split='train', transform=None, cache_dir='.'):
        """
        Args:
            domains: config   
            split: 'train'  'val'
            transform: torchvision transforms
            cache_dir:    
        """
        self.domains = domains
        self.split = split
        self.transform = transform
        self.image_paths = []
        self.labels = []  # 0: nature, 1: ai
        
        domain_names = '_'.join(sorted([d['name'] for d in domains]))
        self.cache_path = Path(cache_dir) / f"dataset_cache_{domain_names}_{self.split}.pkl"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._load_data()
    
    def _load_data(self):
        if self.cache_path.exists():
            with open(self.cache_path, 'rb') as f:
                cached_data = pickle.load(f, encoding='latin1')
            self.image_paths = cached_data['image_paths']
            self.labels = cached_data['labels']
        else:
            
            for domain in self.domains:
                domain_name = domain['name']
                structure = domain.get('structure', 'simple')
                
                if structure == 'class_based':
                    nature_paths, ai_paths = self._load_class_based_data(domain)
                    
                    self.image_paths.extend(nature_paths)
                    self.image_paths.extend(ai_paths)
                    self.labels.extend([0] * len(nature_paths))
                    self.labels.extend([1] * len(ai_paths))
                else:
                    weight = domain.get('weight', 1.0)
                    
                    if self.split == 'train':
                        nature_folder = domain['train_nature_folder']
                        ai_folder = domain['train_ai_folder']
                    else: # 'val'
                        nature_folder = domain['val_nature_folder']
                        ai_folder = domain['val_ai_folder']
                    
                    nature_paths = self._get_image_paths(nature_folder)
                    ai_paths = self._get_image_paths(ai_folder)
                    
                    if not nature_paths or not ai_paths:
                        continue
                        
                    num_samples = min(len(nature_paths), len(ai_paths))
                    weighted_samples = int(num_samples * weight)
                    
                    if weighted_samples > 0:
                        nature_sampled = random.sample(nature_paths, weighted_samples)
                        ai_sampled = random.sample(ai_paths, weighted_samples)
                        
                        self.image_paths.extend(nature_sampled)
                        self.image_paths.extend(ai_sampled)
                        self.labels.extend([0] * len(nature_sampled))
                        self.labels.extend([1] * len(ai_sampled))
                        
            
            if self.image_paths:
                temp_list = list(zip(self.image_paths, self.labels))
                random.shuffle(temp_list)
                self.image_paths, self.labels = zip(*temp_list)
                self.image_paths, self.labels = list(self.image_paths), list(self.labels)
                
                with open(self.cache_path, 'wb') as f:
                    pickle.dump({'image_paths': self.image_paths, 'labels': self.labels}, f)
                
                if self.labels:
                    print(f"   Nature: {self.labels.count(0)}, AI: {self.labels.count(1)}")
    
    def _load_class_based_data(self, domain):
        """
        [] class_based      .
        """
        base_folder = Path(domain['base_folder'])
        real_subdir = domain.get('real_subdir', '0_real')
        fake_subdir = domain.get('fake_subdir', '1_fake')
        weight = domain.get('weight', 1.0)
        
        sampled_nature_paths = []
        sampled_ai_paths = []
        
        
        class_folders = [d for d in base_folder.iterdir() if d.is_dir()]
        for class_folder in class_folders:
            nature_paths_cls = self._get_image_paths(str(class_folder / real_subdir))
            ai_paths_cls = self._get_image_paths(str(class_folder / fake_subdir))

            if not nature_paths_cls or not ai_paths_cls:
                continue

            num_samples_cls = min(len(nature_paths_cls), len(ai_paths_cls))
            weighted_samples_cls = int(num_samples_cls * weight)

            if weighted_samples_cls > 0:
                sampled_nature_paths.extend(random.sample(nature_paths_cls, weighted_samples_cls))
                sampled_ai_paths.extend(random.sample(ai_paths_cls, weighted_samples_cls))
        
        return sampled_nature_paths, sampled_ai_paths
    
    def _get_image_paths(self, folder):
        folder_path = Path(folder)
        if not folder_path.exists():
            return []
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        image_paths = []
        
        for ext in image_extensions:
            image_paths.extend(folder_path.glob(f'**/*{ext}'))
            image_paths.extend(folder_path.glob(f'**/*{ext.upper()}'))
        
        return [str(p) for p in set(image_paths)]
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Try to load the requested image, if failed try random other images
        max_retries = 5
        original_idx = idx

        for attempt in range(max_retries):
            image_path = self.image_paths[idx]
            label = self.labels[idx]

            try:
                image = Image.open(image_path).convert('RGB')
                # Verify image is valid by accessing its size
                _ = image.size
                break
            except Exception as e:
                idx = random.randint(0, len(self.image_paths) - 1)
        else:
            # All retries failed, return a placeholder as last resort
            image = Image.new('RGB', (224, 224), color='gray')
            label = self.labels[original_idx]

        if self.transform:
            image = self.transform(image)

        return image, label
