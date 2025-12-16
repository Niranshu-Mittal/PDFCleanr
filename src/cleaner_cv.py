import cv2

def clean_page_adaptive(image_np):
    """
    Cleans page using Adaptive Gaussian Thresholding.
    Best for immediate results without training.
    """
    # Ensure grayscale
    if len(image_np.shape) == 3:
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_np

    # Denoise slightly
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # Adaptive Thresholding
    cleaned = cv2.adaptiveThreshold(
        denoised, 
        255, 
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 
        15,  # Block size
        15   # Constant (increase to remove more background noise)
    )

    return cleaned