import os
import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class NusWideDataset(Dataset):
    def __init__(self, root, Set, num_labels, transform=None, target_transform=None):
        """
        Args:
            annotations_file (str): Path to the annotations CSV file.
            img_dir (str): Directory containing images.
            transform (callable, optional): Optional transform to be applied on an image.
        """
        
        annotations_file = os.path.join(root, f"{Set}_processed_images.csv")
           
        self.img_labels = pd.read_csv(annotations_file)
    
        self.img_dir = root
        self.transform = transform
        self.num_labels = num_labels

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        # Get the image path
        img_name = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = Image.open(img_name).convert("RGB")
        
        # Get the category labels
        labels_str = self.img_labels.iloc[idx, 1]
        labels = list(map(int, labels_str.split(',')))  # Convert to a list of integers
        
        # Create an all-zero multi-hot vector
        multi_hot = np.zeros(self.num_labels, dtype=np.int64)
        
        # Set entries for the corresponding labels to 1
        for label in labels:
            multi_hot[label] = 1

        # Apply the transform to the image if provided
        if self.transform:
            image = self.transform(image)

        # Return a dictionary containing the image, labels, and path
        return {"image": image, "labels": multi_hot, "imageIDs": img_name}
