import sys
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add the project root to path so we can import 'models'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.unet import DocumentUNet
from training.dataset import DenoisingDataset

# Configuration
DIRTY_DIR = "training/data/train_dirty"
CLEAN_DIR = "training/data/train_clean"
WEIGHTS_SAVE_PATH = "../models/weights/best_model.pth"
EPOCHS = 50
BATCH_SIZE = 4
LEARNING_RATE = 1e-4

def train_model():
    # 1. Setup Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")

    # 2. Prepare Data
    dataset = DenoisingDataset(DIRTY_DIR, CLEAN_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # 3. Initialize Model
    model = DocumentUNet().to(device)
    
    # 4. Loss and Optimizer
    # MSELoss is good for pixel-to-pixel similarity
    criterion = nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 5. Training Loop
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        
        for batch_idx, (dirty, clean) in enumerate(dataloader):
            dirty, clean = dirty.to(device), clean.to(device)
            
            # Forward pass
            outputs = model(dirty)
            loss = criterion(outputs, clean)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.6f}")

        # Save weights every 10 epochs
        if (epoch + 1) % 10 == 0:
            os.makedirs(os.path.dirname(WEIGHTS_SAVE_PATH), exist_ok=True)
            torch.save(model.state_dict(), WEIGHTS_SAVE_PATH)
            print(f"Weights saved to {WEIGHTS_SAVE_PATH}")

    print("Training Complete!")

if __name__ == "__main__":
    if not os.path.exists(DIRTY_DIR) or not os.path.exists(CLEAN_DIR):
        print("Error: Data folders not found. Please create 'training/data/train_dirty' and 'training/data/train_clean'.")
    else:
        train_model()