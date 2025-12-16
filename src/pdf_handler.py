import pdf2image
import img2pdf
from pdf2image import convert_from_path
import numpy as np
import cv2
import os

# src/pdf_handler.py

import os # Make sure to import os
from pdf2image import convert_from_path
import numpy as np

def convert_pdf_to_images(pdf_path, dpi=150):
    try:
        # POINT TO THE POPPLER BIN FOLDER HERE
        # We assume 'poppler' is inside your project root D:\PDFCleanr\poppler
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        poppler_path = os.path.join(project_root, "poppler", "Library", "bin") 
        
        # Note: Depending on the zip, the bin folder might be 'poppler/bin' or 'poppler/Library/bin'
        # Check your folder! If you see 'pdftoppm.exe' inside, that is the correct folder.

        pil_images = convert_from_path(pdf_path, dpi=dpi, poppler_path=poppler_path)
        return [np.array(img) for img in pil_images]
        
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")
        # Help user debug path if it fails
        print(f"Attempted to use poppler at: {poppler_path}")
        return []

def save_images_as_pdf(images_list, output_path):
    """Converts list of processed Numpy images back to PDF."""
    pdf_bytes = []
    for img in images_list:
        # Encode image to JPEG bytes
        is_success, buffer = cv2.imencode(".jpg", img)
        if is_success:
            pdf_bytes.append(buffer.tobytes())
            
    if pdf_bytes:
        with open(output_path, "wb") as f:
            f.write(img2pdf.convert(pdf_bytes))