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

    return (load_dataset,)


@app.cell
def _(load_dataset):
    ds = load_dataset("llamaindex/ExtractBench", split='short')
    return (ds,)


@app.cell
def _(ds):
    for ex in ds[:10]:
        print(ex)


if __name__ == "__main__":
    app.run()
