# import torch
# import cv2
# import numpy as np
# from models.unet import DocumentUNet

# class DeepLearningCleaner:
#     def __init__(self, weights_path='models/weights/best_model.pth'):
#         # FORCE CPU usage to prevent out-of-memory crash
#         self.device = torch.device('cpu')
#         self.model = DocumentUNet().to(self.device)
        
#         # Try to load weights
#         try:
#             self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
#             self.model.eval()
#             print(f"Deep Learning Model Loaded on {self.device}")
#         except FileNotFoundError:
#             print(f"CRITICAL WARNING: No weights found at {weights_path}.")
#             print("Please train the model first or switch to CV mode in main.py")

#     def clean_page(self, image_np):
#         # 1. Preprocess
#         h, w = image_np.shape[:2]
#         if len(image_np.shape) == 3:
#             gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
#         else:
#             gray = image_np
        
#         # Resize for U-Net (divisible by 16)
#         new_h = (h // 16) * 16
#         new_w = (w // 16) * 16
#         img_resized = cv2.resize(gray, (new_w, new_h))
        
#         img_tensor = torch.from_numpy(img_resized).float() / 255.0
#         img_tensor = img_tensor.unsqueeze(0).unsqueeze(0).to(self.device)

#         # 2. Inference
#         with torch.no_grad():
#             output_tensor = self.model(img_tensor)

#         # 3. Postprocess
#         output = output_tensor.squeeze().cpu().numpy()
#         output = (output * 255).astype(np.uint8)
        
#         # Resize back to original
#         output = cv2.resize(output, (w, h))
#         return output





import torch
import cv2
import numpy as np
from models.unet import DocumentUNet

class DeepLearningCleaner:
    def __init__(self, weights_path='models/weights/best_model.pth'):
        # 1. Force CPU (It's safer for memory, though slightly slower)
        self.device = torch.device('cpu')
        print(f"Running Inference on: {self.device}")
        
        self.model = DocumentUNet().to(self.device)
        
        # Load weights
        try:
            # map_location ensures we load GPU weights onto CPU cleanly
            state_dict = torch.load(weights_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
        except FileNotFoundError:
            print(f"CRITICAL WARNING: No weights found at {weights_path}.")

    def clean_page(self, image_np):
        """
        Safely cleans a page by resizing it to a manageable size first.
        """
        # Store original size to resize back later
        original_h, original_w = image_np.shape[:2]

        # 1. Preprocess: Convert to Grayscale
        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_np
        
        # 2. FIXED SIZE RESIZING (Crucial Step)
        # We resize to 1024x1024 (or similar). This keeps memory usage low (~500MB).
        # It also matches your training data better than a massive 3000px image.
        target_size = (1024, 1024)
        img_resized = cv2.resize(gray, target_size)
        
        # Normalize (0-1) and create tensor
        img_tensor = torch.from_numpy(img_resized).float() / 255.0
        # Add dimensions: [Batch_Size, Channels, Height, Width] -> [1, 1, 1024, 1024]
        img_tensor = img_tensor.unsqueeze(0).unsqueeze(0).to(self.device)

        # 3. Inference (No Gradients = Less Memory)
        with torch.no_grad():
            output_tensor = self.model(img_tensor)

        # 4. Postprocess
        output = output_tensor.squeeze().cpu().numpy()
        output = (output * 255).astype(np.uint8)
        
        # 5. Resize back to original high resolution
        output_high_res = cv2.resize(output, (original_w, original_h))
        
        # Optional: Threshold to make it crisp black/white
        _, final_binary = cv2.threshold(output_high_res, 127, 255, cv2.THRESH_BINARY)
        
        return final_binary