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
        # 获取图像路径
        img_name = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = Image.open(img_name).convert("RGB")
        
        # 获取多标签
        labels_str = self.img_labels.iloc[idx, 1]
        labels = list(map(int, labels_str.split(',')))  # 转换为整数列表
        
        # 创建一个全为 0 的 multi-hot 向量
        multi_hot = np.zeros(self.num_labels, dtype=np.int64)
        
        # 对应标签位置设置为 1
        for label in labels:
            multi_hot[label] = 1

        # 如果存在 transform，则应用于图片
        if self.transform:
            image = self.transform(image)

        # 返回包含图像、标签和路径的字典
        return {"image": image, "labels": multi_hot, "imageIDs": img_name}
