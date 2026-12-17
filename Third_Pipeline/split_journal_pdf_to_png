#COLAB SCRIPT

#mount google drive
from google.colab import drive
drive.mount('/content/drive')

#move to folder with journal entry pdf
cd /content/drive/MyDrive/2026_2027/cs156/assignment_3

#install dependencies
!pip install pymupdf
from pathlib import Path
import pymupdf

#set pdf path and output folder path for pngs
pdf_path = "/content/drive/MyDrive/2026_2027/cs156/assignment_3/test_journals.pdf"
output_folder = Path("/content/drive/MyDrive/2026_2027/cs156/assignment_3/journal_test_png")

#create the new folder (if it doesn't exist)
output_folder.mkdir(parents=True, exist_ok=True)

#open the pdf path and save each page as a png
with pymupdf.open(pdf_path) as doc:
    for page_num, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=150) # dpi=150 for sharper text
        output_file = output_folder / f"page_{page_num:03d}.png"
        pix.save(output_file)

#will give an error once all pdf pages are pngs
