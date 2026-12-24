import fitz
import json
import io
from datasets import load_dataset
from pathlib import Path
from PIL import Image


def pdf_to_images(pdf_path, target_longest_image_dim=1024):
    images = []

    with fitz.open(pdf_path) as doc:
        for page in doc:

            # Get PDF page dimensions in points
            width = page.rect.width
            height = page.rect.height

            # Calculate scaling factor
            longest_dim = max(width, height)
            scale = target_longest_image_dim / longest_dim

            # Render page at the calculated scale
            pix = page.get_pixmap(
                matrix=fitz.Matrix(scale, scale),
                colorspace=fitz.csRGB,
                alpha=False
            )

            # Convert to PIL image
            image = pix.pil_image()

            images.append(image)

    return images

def load_split(split: str, limit: int, data_root: str = "./data"):
    ds = load_dataset("llamaindex/ExtractBench", split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    if len(ds) == 0:
        raise ValueError(f"Split '{split}' is empty. Check the limit or the split name.")
    
    items = []
    for ex in ds:
        pdf_path = Path("../ExtractBench/data")/  f"{ex['id']}.pdf"
        if not pdf_path.exists():
            raise FileNotFoundError(
                f"PDF not found: {pdf_path}. "
                f"Run `uv run extract-bench download` first."
            )
    
        items.append({
            "id": ex['id'],
            "pdf_path": str(object=pdf_path),
            "schema": json.loads(ex["data_schema"]),
            "expected": json.loads(ex["expected_output"]),
        })
    return items

def build_prompt(schema: dict) -> str:
    system_prompt = """
        You are extracting structured data from a
        document according to the provided JSON schema.
        Return only the JSON that matches the schema.
        Use null for fields not present in the document.
        When the schema includes a list field, populate
        every relevant row visible in the document –
        do not return an empty list when rows are present.
        """

    schema_json = json.dumps(
        schema,
        indent=2,
        ensure_ascii=False
    )

    user_prompt = f"""
        Extract every field from the attached document
        according to the schema. Return JSON only.
        Use null for fields not present in the document.
        Whenever the schema declares a list field,
        enumerate every row visible in the document.

        JSON Schema:
        {schema_json}
        """

    return (
        system_prompt.strip()
        + "\n\n"
        + user_prompt.strip()
    )
    
def _safe_filename(doc_id: str) -> str:
    """Flatten an ID such as ``short/00581-2011-p0050`` into a file name."""
    return str(doc_id).replace("/", "__").replace("\\", "__")


def _write_json(path: Path, payload: dict) -> Path:
    """Write JSON atomically so interrupted runs never leave partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    tmp_path.replace(path)
    return path


def save_prediction(output_dir: Path, doc_id: str, pred) -> Path:
    """Save one raw prediction to ``<output_dir>/predictions/<doc_id>.json``."""
    path = (
        Path(output_dir).expanduser()
        / "predictions"
        / f"{_safe_filename(doc_id)}.json"
    )
    return _write_json(path, {"id": doc_id, "prediction": pred})


def save_metrics(output_dir: Path, doc_id: str, metrics: dict) -> Path:
    """Save per-document performance metrics to ``<output_dir>/metrics/<doc_id>.json``."""
    path = (
        Path(output_dir).expanduser()
        / "metrics"
        / f"{_safe_filename(doc_id)}.json"
    )
    return _write_json(path, {"id": doc_id, **metrics})
