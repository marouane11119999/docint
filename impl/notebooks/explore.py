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
    from utils.utils import load_split,pdf_to_images

    return load_split, mo, pdf_to_images


@app.cell
def _(load_split, mo, pdf_to_images):
    docs = load_split('short',10)
    output = []

    for doc in docs:
        output.append(mo.md(f"## Document: {doc['id']}"))
        output.append(mo.md(f"Schema available: {doc['schema'] is not None}"))

        images = pdf_to_images(doc['pdf_path'])

        for i, img in enumerate(images):
            output.append(mo.md(f"### Page {i + 1}"))
            output.append(mo.image(img, width=700))

    mo.vstack(output)


if __name__ == "__main__":
    app.run()
