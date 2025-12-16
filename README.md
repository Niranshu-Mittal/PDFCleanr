# AI Document Restoration

## Setup
1. Install Poppler (Required for PDF processing).
2. Install Python libraries: `pip install -r requirements.txt`
3. Place your dirty PDFs in `data/input/`.

## Usage
Run the main script:
`python main.py`

## Modes
- **CV Mode (Default):** Uses Adaptive Thresholding (No training required).
- **DL Mode:** Uses U-Net (Requires trained weights in `models/weights/`).