import numpy as np
import cv2

def is_blank_page(image_np, threshold=10.0):
    """
    Returns True if page is blank (low variance in pixel intensity).
    """
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    std_dev = np.std(gray)
    # If standard deviation is less than threshold, it's a solid color (blank)
    return std_dev < threshold