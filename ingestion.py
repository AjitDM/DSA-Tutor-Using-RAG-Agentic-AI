# import pdfplumber
# import pytesseract
# from pdf2image import convert_from_path
# from PIL import Image
# from dataclasses import dataclass

# @dataclass
# class PageAsset:
#     page: int
#     text: str
#     image: Image.Image
#     type: str   # "text", "ocr", "image"

# def pdf_to_page_assets(pdf_path: str):
#     assets = []
#     pages_as_images = convert_from_path(pdf_path, dpi=200)

#     with pdfplumber.open(pdf_path) as pdf:
#         for i, page in enumerate(pdf.pages, start=1):
#             text = page.extract_text()
#             img = pages_as_images[i-1]

#             if text and text.strip():
#                 # Native text page
#                 assets.append(PageAsset(page=i, text=text.strip(), image=img, type="text"))
#             else:
#                 # No text layer → OCR
#                 ocr_text = pytesseract.image_to_string(img)
#                 if ocr_text.strip():
#                     assets.append(PageAsset(page=i, text=ocr_text.strip(), image=img, type="ocr"))
#                 else:
#                     # Pure image/diagram
#                     assets.append(PageAsset(page=i, text="", image=img, type="image"))
#     return assets


import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
from dataclasses import dataclass

@dataclass
class PageAsset:
    page: int
    text: str
    image: Image.Image
    type: str   # "text", "ocr", "image"

def pdf_to_page_assets(pdf_path: str):
    """
    Ingests a PDF and returns a list of PageAsset objects.
    Handles mixed content:
    - Native text pages
    - Scanned text (OCR)
    - Pure images/diagrams
    """
    assets = []
    pages_as_images = convert_from_path(pdf_path, dpi=200)

    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            img = pages_as_images[i-1]

            if text and text.strip():
                # Case 1: Native text
                assets.append(PageAsset(page=i, text=text.strip(), image=img, type="text"))
            else:
                # Case 2: No text layer → OCR
                ocr_text = pytesseract.image_to_string(img)
                if ocr_text.strip():
                    assets.append(PageAsset(page=i, text=ocr_text.strip(), image=img, type="ocr"))
                else:
                    # Case 3: Pure image/diagram
                    assets.append(PageAsset(page=i, text="", image=img, type="image"))
    return assets