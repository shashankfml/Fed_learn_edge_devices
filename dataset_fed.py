import os
import random
import numpy as np
import pandas as pd
import gdown, zipfile
from PIL import Image
from pathlib import Path


import sklearn
import albumentations
import matplotlib.pyplot as plt

import torch
import torchvision
import torch.nn as nn
from torchvision import transforms



def download_isic_dataset(dataset_name, download_dir):
    # Ensure necessary directories exist
    data_dir = os.path.join(download_dir, 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    extract_to = os.path.join(data_dir, dataset_name)
    
    # Check if the dataset is already downloaded
    if os.path.exists(extract_to):
        print('Data already downloaded...')
        return extract_to
    
    print('Downloading data...')
    
    # Google Drive file ID and filename
    file_id = '15uNMnR3IoZaQYPoIAHJJeEfgACM5RBH3'
    filename = 'ISIC_2019.zip'
    output = os.path.join(download_dir, filename)
    url = f'https://drive.google.com/uc?id={file_id}'
    
    # Download the file
    print(f"Downloading file from {url} to {output}")
    gdown.download(url, output, quiet=False)
    
    # Check if the file was downloaded
    if not os.path.exists(output):
        raise FileNotFoundError(f"Failed to download the file. Path '{output}' does not exist.")
    
    # Extract the downloaded zip file
    os.makedirs(extract_to, exist_ok=True)
    try:
        with zipfile.ZipFile(output, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
            print(f'File extracted to {extract_to}')
    except zipfile.BadZipFile:
        raise zipfile.BadZipFile("The downloaded file is not a zip file or it is corrupted.")
    
    return extract_to

class Isic2019Raw(torch.utils.data.Dataset):
    """Pytorch dataset containing all the features, labels and datacenter
    information for Isic2019.

    Attributes
    ----------
    image_paths: list[str]
        the list with the path towards all features
    targets: list[int]
        the list with all classification labels for all features
    centers: list[int]
        the list for all datacenters for all features
    X_dtype: torch.dtype
        the dtype of the X features output
    y_dtype: torch.dtype
        the dtype of the y label output
    augmentations:
        image transform operations from the albumentations library,
        used for data augmentation
    data_path: str
        If data_path is given it will ignore the config file and look for the
        dataset directly in data_path. Defaults to None.

    Parameters
    ----------
    X_dtype :
    y_dtype :
    augmentations :
    """
    dataset_downloaded = False
    
    def __init__(self, X_dtype=torch.float32, y_dtype=torch.int64, augmentations=None, data_path=None):
        """
        Cf class docstring
        """


        if not (os.path.exists(data_path)):
            raise ValueError(f"The string {data_path} is not a valid path.")

        if not Isic2019Raw.dataset_downloaded:
            self.input_path = download_isic_dataset('ISIC_2019', data_path)
            Isic2019Raw.dataset_downloaded = True
        else:
            self.input_path = os.path.join(data_path, 'data', 'ISIC_2019')
        # input_path = download_isic_dataset('ISIC_2019', data_path)


        if not (os.path.exists(data_path)):
            raise ValueError(f"The string {data_path} is not a valid path.")
        
        
        # input_path = data_path



        self.dic = {"input_preprocessed": os.path.join(self.input_path, "ISIC_2019_Training_Input_preprocessed"), "train_test_split": os.path.join(self.input_path, "train_test_split"),}
        self.X_dtype = X_dtype
        self.y_dtype = y_dtype
        df2 = pd.read_csv(self.dic["train_test_split"])
        
        images = df2.image.tolist()
        self.image_paths = [os.path.join(self.dic["input_preprocessed"], image_name + ".jpg") for image_name in images]
        self.targets = df2.target
        self.augmentations = augmentations
        self.centers = df2.center

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = np.array(Image.open(image_path))
        target = self.targets[idx]

        # Image augmentations
        if self.augmentations is not None:
            augmented = self.augmentations(image=image)
            image = augmented["image"]

        image = np.transpose(image, (2, 0, 1)).astype(np.float32)

        return (torch.tensor(image, dtype=self.X_dtype), torch.tensor(target, dtype=self.y_dtype),)



class FedIsic2019(Isic2019Raw):
    """
    Pytorch dataset containing for each center the features and associated labels
    for the Isic2019 federated classification.
    One can instantiate this dataset with train or test data coming from either of
    the 6 centers it was created from or all data pooled.
    The train/test split is fixed and given in the train_test_split file.

    Parameters
    ----------
    center : int, optional
        Default to 0
    train : bool, optional
        Default to True
    pooled : bool, optional
        Default to False
    debug : bool, optional
        Default to False
    X_dtype : torch.dtype, optional
        Default to torch.float32
    y_dtype : torch.dtype, optional
        Default to torch.int64
    data_path: str
        If data_path is given it will ignore the config file and look for the
        dataset directly in data_path. Defaults to None.
    """

    def __init__(self, 
        center: int = 0, 
        train: bool = True, 
        X_dtype: torch.dtype = torch.float32,
        y_dtype: torch.dtype = torch.int64,
        data_path: str = None,
        round_: int = 0,
        cid: int = 0,
        Drift: bool=False,
    ):
        """Cf class docstring"""
        sz = 200
        if train:
            augmentations = albumentations.Compose(
                [
                    albumentations.RandomScale(0.07),
                    albumentations.Rotate(50),
                    albumentations.RandomBrightnessContrast(0.15, 0.1),
                    albumentations.Flip(p=0.5),
                    albumentations.Affine(shear=0.1),
                    albumentations.RandomCrop(sz, sz),
                    albumentations.CoarseDropout(random.randint(1, 8), 16, 16),
                    albumentations.Normalize(always_apply=True),
                ]
            )
        else:
            augmentations = albumentations.Compose(
                [
                    albumentations.CenterCrop(sz, sz),
                    albumentations.Normalize(always_apply=True),
                ]
            )

        super().__init__(X_dtype=X_dtype, y_dtype=y_dtype, augmentations=augmentations, data_path=data_path,)

        self.center = center
        self.train_test = "train" if train else "test"
        self.key = self.train_test + "_" + str(self.center)
        self.cid = cid

        self.centers = [self.cid] 

        df = pd.read_csv(self.dic["train_test_split"])

        df2 = df[(df['fold'] == self.train_test) & (df['center'].isin(self.centers))].reset_index(drop=True)

        images = df2.image.tolist()

        self.image_paths = [os.path.join(self.dic["input_preprocessed"], image_name + ".jpg") for image_name in images]
        self.targets = df2.target
        self.centers = df2.center


# Custom dataset class to filter CIFAR-10 based on desired classes
class FedCIFAR10(torch.utils.data.Dataset):
    def __init__(self, root=None, train=True, download=False,cid = 0, Drift=False):
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        self.cid = cid
        if self.cid == 0:
            target_classes = ['bird', 'cat', 'deer', 'dog'] 
        elif cid == 1:
            target_classes = ['airplane', 'automobile']
        elif cid == 2:
            target_classes = ['car', 'ship']
        else:
            target_classes = ['frog','horse']
        
        self.target_classes = target_classes
        path = os.path.join(root, 'data', 'CIFAR10')
        self.cifar10 = torchvision.datasets.CIFAR10(root=path, train=train, download=download)
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.cifar10.classes)}

        # Filter indices for the desired classes
        self.indices = [idx for idx, target in enumerate(self.cifar10.targets)
                        if self.cifar10.classes[target] in self.target_classes]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        img, target = self.cifar10[real_idx]
        if self.transform:
            img = self.transform(img)
        return img, target




