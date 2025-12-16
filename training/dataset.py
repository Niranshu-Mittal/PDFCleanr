import os
import cv2
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image

class DenoisingDataset(Dataset):
    def __init__(self, dirty_dir, clean_dir, transform=None):
        self.dirty_dir = dirty_dir
        self.clean_dir = clean_dir
        self.dirty_images = sorted(os.listdir(dirty_dir))
        self.clean_images = sorted(os.listdir(clean_dir))
        self.transform = transform

    def __len__(self):
        return len(self.dirty_images)

    def __getitem__(self, idx):
        # Load images
        dirty_path = os.path.join(self.dirty_dir, self.dirty_images[idx])
        clean_path = os.path.join(self.clean_dir, self.clean_images[idx])

        # Open as Grayscale
        dirty_img = Image.open(dirty_path).convert("L")
        clean_img = Image.open(clean_path).convert("L")

        # Resize to fixed size for training (e.g., 256x256 or 512x512)
        # U-Net needs dimensions divisible by 16
        resize = transforms.Resize((256, 256)) 
        dirty_img = resize(dirty_img)
        clean_img = resize(clean_img)

        # Convert to Tensor (0-1 range)
        to_tensor = transforms.ToTensor()
        dirty_tensor = to_tensor(dirty_img)
        clean_tensor = to_tensor(clean_img)

        return dirty_tensor, clean_tensor