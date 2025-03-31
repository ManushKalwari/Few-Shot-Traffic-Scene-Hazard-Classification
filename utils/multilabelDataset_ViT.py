import torch
from PIL import Image
import numpy as np
import os


class MultiLabelDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, label_dict=None, transform=None, num_classes=14):
        """
        Args:
        - img_dir (str): contains the path to directory containing images.
        - label_dict (dict): optional, a dict that can map the image name (without jpg) to label info. 
        - transformation: optional, image transformation (may different for different pipeline).
        - num_classes: 14, default for our project. 
        """
        self.img_dir = img_dir
        self.labels = label_dict # # Expected format: {"image_name": {"labels": [class_indices]}}
        self.transform = transform
        self.num_classes = num_classes
        self.img_names = os.listdir(img_dir) # ensure consistent orders 

    def __len__(self):
        # return the total number of images 
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)

        # Load image, using PIL 
        img = Image.open(img_path).convert('RGB')

        # Get multi-hot label vector
        if self.labels is not None:
            label_key = img_name.replace('.jpg', '')
            label_indices = self.labels.get(label_key, {"labels": []})["labels"]
            label_vector = np.zeros(self.num_classes, dtype=np.float32)
            label_vector[label_indices] = 1
        else:
            # no labels for test dataset
            label_vector = np.zeros(self.num_classes, dtype=np.float32)  # for unlabeled test

        # Apply transforms
        if self.transform:
            img = self.transform(img) # stays on cpu

        return img, torch.tensor(label_vector, dtype=torch.float32)