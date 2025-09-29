import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import tifffile

def get_task_details(task: int) -> (int, list[str]):
    if task == 1:
        return 3, ['Ref', 'Particle', 'Crack']
    elif task == 2:
        return 2, ['Ref', 'Degree']
    elif task == 3:
        return 2, ['Ref', 'Distance']
    else:
        raise ValueError(f"Unknown task: {task}")

def read_image(path, normalize=True, max_value=65535.0):
    img_np = tifffile.imread(path).astype(np.float32)
    if normalize:
        img_np /= max_value
    return img_np

def downsample_image_np(img_np, target_size):
    if img_np.shape[0] > target_size[0] and img_np.shape[1] > target_size[1]:
        stride_y = img_np.shape[0] // target_size[0]
        stride_x = img_np.shape[1] // target_size[1]
        return img_np[::stride_y, ::stride_x][:target_size[0], :target_size[1]]
    return img_np

class RingBeamDataset(Dataset):
    def __init__(self, root_path, target_size=(256, 256), normalize=True, task=1):
        self.root_path = root_path
        self.target_size = target_size
        self.normalize = normalize
        self.max_value = 4096.0 if normalize else 1.0
        
        self.num_classes, self.class_names = get_task_details(task)
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        
        self.items = []
        for class_name in self.class_names:
            image_dir = os.path.join(self.root_path, class_name)
            
            if not os.path.isdir(image_dir):
                print(f"Warning: Directory not found: {image_dir}")
                continue
                
            for fname in os.listdir(image_dir):
                if fname.lower().endswith('.tif'):
                    self.items.append((os.path.join(image_dir, fname), self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = read_image(path, normalize=self.normalize, max_value=self.max_value)
        if self.target_size is not None:
            img = downsample_image_np(img, self.target_size)
        tensor = torch.from_numpy(img.copy()).unsqueeze(0)
        return tensor, int(label), os.path.basename(path)

class BeamFeatureDataset(Dataset):
    def __init__(self, features_root_dir):
        self.features_root_dir = features_root_dir
        self.items = []
        
        task_str = os.path.basename(features_root_dir)
        try:
            task_num = int(task_str.replace('task', ''))
            _, self.class_names = get_task_details(task_num)
        except (ValueError, IndexError):
            print(f"Warning: Could not infer task from directory {features_root_dir}. Defaulting to task 1.")
            _, self.class_names = get_task_details(1)
            
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}

        for class_name in self.class_names:
            class_dir = os.path.join(self.features_root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith('.pt'):
                    self.items.append((os.path.join(class_dir, fname), self.class_to_idx[class_name]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        data = torch.load(path, weights_only=True)
        feature_tensor = data['feature']
        return feature_tensor, label, os.path.basename(path)