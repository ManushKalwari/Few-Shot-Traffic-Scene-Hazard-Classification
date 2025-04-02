import torch
from PIL import Image
import numpy as np
import os

class MultiLabelDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, image_names, labels_dict, classes, transform=None):
        """
        Args:
            image_dir: Path to image directory
            image_names: List of image names (without extension)
            labels_dict: The original labels dictionary from JSON
            classes: Classes dictionary
            transform: Optional image transforms
        """
        self.image_dir = image_dir
        self.image_names = image_names
        self.labels_dict = labels_dict
        self.classes = classes
        self.transform = transform
        self.num_classes = len(classes)
        
        # Create mapping from image names to their labels
        self.name_to_label = {name: labels_dict[name]['labels'] for name in image_names}

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        
        # Load image
        img_path = os.path.join(self.image_dir, f"{img_name}.jpg")
        img = Image.open(img_path).convert('RGB')
        
        # Get labels for this image
        class_indices = self.name_to_label[img_name]
        
        # Create multi-hot vector
        label_vector = np.zeros(self.num_classes, dtype=np.float32)
        label_vector[class_indices] = 1
        
        # Apply transforms
        if self.transform:
            img = self.transform(img)
            
        return img, torch.tensor(label_vector)