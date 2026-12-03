# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.26.0",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import pandas as pd
    from pathlib import Path
    from datasets import load_dataset
    import json
    import sys
    import marimo as mo
    sys.path.insert(0, "/home/marouane/Uni/thesis/work/docint/impl")
    from utils.utils import load_split

    return (load_split,)


@app.cell
def _(load_split):
    docs = load_split('short',10)

    return (docs,)


@app.cell
def _(docs):
    import fitz
    from PIL import Image
    def pdf_to_images(pdf_path, dpi=170):
        images = []

        with fitz.open(pdf_path) as doc:
            for page in doc:
                pix = page.get_pixmap(
                    dpi=dpi,
                    colorspace=fitz.csRGB,
                    alpha=False
                )
                image = pix.pil_image()
                images.append(image)
        return images
    
    images = pdf_to_images(docs[0]['pdf_path'])
    return (images,)


@app.cell
def _(images):
    images


if __name__ == "__main__":
    app.run()
