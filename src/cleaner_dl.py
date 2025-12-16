import torch
import cv2
import numpy as np
from models.unet import DocumentUNet

class DeepLearningCleaner:
    def __init__(self, weights_path='models/weights/best_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = DocumentUNet().to(self.device)
        
        # Try to load weights
        try:
            self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
            self.model.eval()
            print(f"Deep Learning Model Loaded on {self.device}")
        except FileNotFoundError:
            print(f"CRITICAL WARNING: No weights found at {weights_path}.")
            print("Please train the model first or switch to CV mode in main.py")

    def clean_page(self, image_np):
        # 1. Preprocess
        h, w = image_np.shape[:2]
        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_np
        
        # Resize for U-Net (divisible by 16)
        new_h = (h // 16) * 16
        new_w = (w // 16) * 16
        img_resized = cv2.resize(gray, (new_w, new_h))
        
        img_tensor = torch.from_numpy(img_resized).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0).to(self.device)

        # 2. Inference
        with torch.no_grad():
            output_tensor = self.model(img_tensor)

        # 3. Postprocess
        output = output_tensor.squeeze().cpu().numpy()
        output = (output * 255).astype(np.uint8)
        
        # Resize back to original
        output = cv2.resize(output, (w, h))
        return output