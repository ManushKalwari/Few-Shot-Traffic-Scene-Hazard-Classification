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
    


# Custom dataset class for test images (no labels)
class TestDataset(torch.utils.data.Dataset):
    def __init__(self, img_dir, img_names, transform=None):
        """
        Args:
        - img_dir (str): contains the path to directory containing images.
        - img_names (list): List of image names to be processed (test images).
        - transform (callable, optional): Optional transform to be applied on an image.
        """
        self.img_dir = img_dir
        self.img_names = img_names
        self.transform = transform

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        img_path = os.path.join(self.img_dir, img_name + '.jpg')  # Assuming .jpg format

        # Load image, using PIL
        img = Image.open(img_path).convert('RGB')

        # Apply transformations
        if self.transform:
            img = self.transform(img)

        return img, img_name  # Return image and the image name
