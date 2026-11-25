import csv
import os
import os.path
import tarfile
from urllib.parse import urlparse
from tqdm import tqdm
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image
import pickle
import pandas as pd

# from util import *
from torchvision import transforms
import ast

object_categories = [
    "clouds",
    "sky",
    "person",
    "street",
    "window",
    "tattoo",
    "wedding",
    "animal",
    "cat",
    "buildings",
    "tree",
    "airport",
    "plane",
    "water",
    "grass",
    "cars",
    "road",
    "snow",
    "sunset",
    "railroad",
    "train",
    "flowers",
    "plants",
    "house",
    "military",
    "horses",
    "nighttime",
    "lake",
    "rocks",
    "waterfall",
    "sun",
    "vehicle",
    "sports",
    "reflection",
    "temple",
    "statue",
    "ocean",
    "town",
    "beach",
    "tower",
    "toy",
    "book",
    "bridge",
    "fire",
    "mountain",
    "rainbow",
    "garden",
    "police",
    "coral",
    "fox",
    "sign",
    "dog",
    "cityscape",
    "sand",
    "dancing",
    "leaf",
    "tiger",
    "moon",
    "birds",
    "food",
    "cow",
    "valley",
    "fish",
    "harbor",
    "bear",
    "castle",
    "boats",
    "running",
    "glacier",
    "swimmers",
    "elk",
    "frost",
    "protest",
    "soccer",
    "flags",
    "zebra",
    "surf",
    "whales",
    "computer",
    "earthquake",
    "map",
]
object_categories_map = {
    "clouds": 0,
    "sky": 1,
    "person": 2,
    "street": 3,
    "window": 4,
    "tattoo": 5,
    "wedding": 6,
    "animal": 7,
    "cat": 8,
    "buildings": 9,
    "tree": 10,
    "airport": 11,
    "plane": 12,
    "water": 13,
    "grass": 14,
    "cars": 15,
    "road": 16,
    "snow": 17,
    "sunset": 18,
    "railroad": 19,
    "train": 20,
    "flowers": 21,
    "plants": 22,
    "house": 23,
    "military": 24,
    "horses": 25,
    "nighttime": 26,
    "lake": 27,
    "rocks": 28,
    "waterfall": 29,
    "sun": 30,
    "vehicle": 31,
    "sports": 32,
    "reflection": 33,
    "temple": 34,
    "statue": 35,
    "ocean": 36,
    "town": 37,
    "beach": 38,
    "tower": 39,
    "toy": 40,
    "book": 41,
    "bridge": 42,
    "fire": 43,
    "mountain": 44,
    "rainbow": 45,
    "garden": 46,
    "police": 47,
    "coral": 48,
    "fox": 49,
    "sign": 50,
    "dog": 51,
    "cityscape": 52,
    "sand": 53,
    "dancing": 54,
    "leaf": 55,
    "tiger": 56,
    "moon": 57,
    "birds": 58,
    "food": 59,
    "cow": 60,
    "valley": 61,
    "fish": 62,
    "harbor": 63,
    "bear": 64,
    "castle": 65,
    "boats": 66,
    "running": 67,
    "glacier": 68,
    "swimmers": 69,
    "elk": 70,
    "frost": 71,
    "protest": 72,
    "soccer": 73,
    "flags": 74,
    "zebra": 75,
    "surf": 76,
    "whales": 77,
    "computer": 78,
    "earthquake": 79,
    "map": 80,
}


def read_image_label(file):
    print("[dataset] read " + file)
    data = dict()
    with open(file, "r") as f:
        for line in f:
            tmp = line.split(" ")
            name = tmp[0]
            label = int(tmp[-1])
            data[name] = label
            # data.append([name, label])
            # print('%s  %d' % (name, label))
    return data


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
    df = df[df.iloc[:, 2] == Set] # nus
    
    # df = df[df.iloc[:, 3] == Set] # open image v6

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


class NusWideDataset(data.Dataset):
    def __init__(self, root, set, transform=None, target_transform=None):
        self.path_images = root
        self.set = set
        self.transform = transform
        self.target_transform = target_transform

        # define path of csv file
        # define filename of csv file
        file_csv = os.path.join(root, "nus_wid_data.csv")

        # Save image records to avoid importing them again
        save_path = os.path.join(root, f"{set}_processed_images.csv")

        self.classes = object_categories
        self.images = read_object_labels_csv(
            file_csv, set, object_categories_map, object_categories, save_path
        )

        print(
            "[dataset] Nus-Wide classification set=%s number of classes=%d  number of images=%d"
            % (set, len(self.classes), len(self.images))
        )

    def __getitem__(self, index):
        path, target = self.images[index]
        img = Image.open(os.path.join(self.path_images, path)).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)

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
            transforms.Resize((448, 448)),
            transforms.ToTensor(),  # Convert PIL.Image to a tensor
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),  # Normalize
        ]
    )

    train_dataset = NusWideDataset("./", "train", transform)
    val_dataset = NusWideDataset("./", "val", transform)

    train_dataloader = data.DataLoader(
        train_dataset, batch_size=20, shuffle=True, num_workers=2
    )

    val_dataloader = data.DataLoader(
        val_dataset, batch_size=20, shuffle=True, num_workers=2
    )

    # train_dataset = NusWideDataset("./images", 'train', inp_name='data/nuswide/nuswide_glove_word2vec.pkl')
    # val_dataset = NusWideDataset("./images", 'val', inp_name='data/nuswide/nuswide_glove_word2vec.pkl')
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
