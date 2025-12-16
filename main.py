import os
import argparse
from src.pdf_handler import convert_pdf_to_images, save_images_as_pdf
from src.utils import is_blank_page
from src.cleaner_cv import clean_page_adaptive
# We import DL cleaner inside the function to avoid errors if weights are missing

# Configuration
INPUT_DIR = "data/input"
OUTPUT_DIR = "data/output"

def process_document(filename, use_dl=False):
    input_path = os.path.join(INPUT_DIR, filename)
    output_path = os.path.join(OUTPUT_DIR, f"clean_{filename}")
    
    print(f"--- Processing {filename} ---")
    
    # Initialize DL cleaner if requested
    dl_cleaner = None
    if use_dl:
        from src.cleaner_dl import DeepLearningCleaner
        dl_cleaner = DeepLearningCleaner()

    # 1. Read PDF
    raw_images = convert_pdf_to_images(input_path)
    if not raw_images:
        return

    cleaned_images = []

    for idx, img in enumerate(raw_images):
        # 2. Check for blank page
        if is_blank_page(img):
            print(f"  Page {idx+1}: Skipped (Blank)")
            continue
        
        # 3. Clean
        if use_dl and dl_cleaner:
            print(f"  Page {idx+1}: Cleaning with U-Net AI...")
            processed_img = dl_cleaner.clean_page(img)
        else:
            print(f"  Page {idx+1}: Cleaning with Adaptive Thresholding...")
            processed_img = clean_page_adaptive(img)
            
        cleaned_images.append(processed_img)

    # 4. Save
    if cleaned_images:
        save_images_as_pdf(cleaned_images, output_path)
        print(f"Done! Saved to {output_path}")
    else:
        print("No valid pages found.")

if __name__ == "__main__":
    # Create folders if they don't exist
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Setup Argument Parser
    parser = argparse.ArgumentParser()
    parser.add_argument('--dl', action='store_true', help='Use Deep Learning (U-Net) instead of OpenCV')
    args = parser.parse_args()

    # Process all files in input folder
    # NEW CODE
    files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(".pdf")]
    
    # Debugging Lines
    print(f"Current Working Directory: {os.getcwd()}")
    print(f"Looking in folder: {os.path.abspath(INPUT_DIR)}")
    try:
        print(f"Files found in folder: {os.listdir(INPUT_DIR)}")
    except FileNotFoundError:
        print("ERROR: The folder 'data/input' does not exist!")
    if not files:
        print(f"No PDFs found in {INPUT_DIR}. Please add some files.")
    
    for file in files:
        process_document(file, use_dl=args.dl)