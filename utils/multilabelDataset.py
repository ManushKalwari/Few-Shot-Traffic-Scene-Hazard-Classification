import torch
from PIL import Image
import numpy as np
import os


class MultiLabelDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, label_dir, transform=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transform = transform
        self.img_names = os.listdir(img_dir)

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name)
        label_path = os.path.join(self.label_dir, img_name.replace('.jpg', '.txt'))

        # Load image
        img = Image.open(img_path).convert('RGB')

        # Load labels (multi-label format)
        with open(label_path, 'r') as f:
            labels = list(map(int, f.read().split()))

        # Create a binary vector for multi-label classification
        # Assuming you know the total number of classes, for example 10 classes
        num_classes = 14
        label_vector = np.zeros(num_classes)
        label_vector[labels] = 1  # Set 1 for the classes present in the image

        # Transform the image (e.g., resize, normalize, etc.)
        if self.transform:
            img = self.transform(img)

        return img, torch.tensor(label_vector, dtype=torch.float32)