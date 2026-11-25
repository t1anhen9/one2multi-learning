import csv
import os
import os.path
import tarfile
from urllib.parse import urlparse
import pandas as pd

import numpy as np
import torch
import torch.utils.data as data
from PIL import Image
import pickle
from tqdm import tqdm

# import util
# from util import *
from torchvision import transforms
import csv
import numpy as np
import torch
from tqdm import tqdm


def read_object_labels_csv(
    file,
    Set,
    object_categories_map,
    object_categories,
    save_path,
):
    # Read CSV data
    df = pd.read_csv(file)
    # Keep only rows that meet the criteria
    df = df[df.iloc[:, 3] == Set]

    # Convert labels in batches
    def map_labels(label_str):
        label_str_list = label_str[1:-1].split(", ")
        return [object_categories_map[l[1:-1]] for l in label_str_list]
    
    # Apply the conversion to the label column
    df['Labels'] = df.iloc[:, 1].apply(map_labels)
    
    # Convert labels to integers
    df['Labels'] = df['Labels'].apply(lambda labels: np.asarray(labels, dtype=np.int32))
    
    # Convert labels to strings for saving
    df['LabelsStr'] = df['Labels'].apply(lambda labels: ",".join(map(str, labels)))

    # Build the final image paths and label strings
    images = list(zip(df.iloc[:, 0], df['LabelsStr']))
    
    # Save to CSV
    df_images = pd.DataFrame(images, columns=['ImagePath', 'Labels'])
    df_images.to_csv(save_path, index=False)

    return images


class OpenImageV6(data.Dataset):
    def __init__(self, root, Set, transform=None, target_transform=None):
        self.root = root
        self.path_images = root
        self.Set = Set
        self.transform = transform
        self.target_transform = target_transform

        # define path of csv file
        # define filename of csv file
        file_csv = os.path.join(root, "data.csv")

        # id map class
        file_id_map_class = os.path.join(root, "mid_to_classes.pth")
        id_map_class = torch.load(file_id_map_class)

        # Build the mapping from ID to class to number
        object_categories = sorted(list(set(id_map_class.values())))

        clss_map_number = {key: index for index, key in enumerate(object_categories)}

        object_categories_map = {
            key: clss_map_number[value]
            for key, value in id_map_class.items()
            if value in clss_map_number
        }

        self.classes = object_categories
        
        Set = 'train'

        # Save image records to avoid importing them again
        save_path = os.path.join(root, f"{Set}_processed_images.csv")

        self.images = read_object_labels_csv(
            file_csv, Set, object_categories_map, object_categories, save_path
        )

        print(
            "[dataset] Open-image v6 classification Set=%s number of classes=%d  number of images=%d"
            % (Set, len(self.classes), len(self.images))
        )

    def __getitem__(self, index):
        path, target = self.images[index]
        img = Image.open(os.path.join(self.path_images, path)).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        sample = {}
        sample["image"] = img
        sample["labels"] = target
        sample["imageIDs"] = path

        return sample

    def __len__(self):
        return len(self.images)

    def get_number_classes(self):
        return len(self.classes)


if __name__ == "__main__":

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),  # Convert PIL.Image to a tensor
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),  # Normalize
        ]
    )

    train_dataset = OpenImageV6("./", "train", transform)
    val_dataset = OpenImageV6("./", "val", transform)

    train_dataloader = data.DataLoader(
        train_dataset, batch_size=20, shuffle=True, num_workers=2
    )

    val_dataloader = data.DataLoader(
        val_dataset, batch_size=20, shuffle=True, num_workers=2
    )

    num_classes = 81
    for i, (images, labels) in enumerate(train_dataloader):
        print(f"Batch {i+1}:")
        print(images)
        print(labels)
        break  # Print only the first batch as an example

    for i, (images, labels) in enumerate(val_dataloader):
        print(f"Batch {i+1}:")
        print(images)
        print(labels)
        break  # Print only the first batch as an example
