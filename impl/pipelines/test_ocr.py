import argparse
import logging
from pathlib import Path

from ..utils.utils import pdf_to_images
from .ocr_llm import OCRPass


def parse_args():
    parser = argparse.ArgumentParser(description="Run OCR on a PDF file.")
    parser.add_argument("path", type=Path, help="Path to the PDF file")
    parser.add_argument("--device", default="GPU", choices=["CPU", "GPU", "NPU"])
    parser.add_argument(
        "--model",
        choices=["minicpmocr", "glmocr"],
        required=True,
        help="OCR backend to run",
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--cache-dir", default="cache_md")
    parser.add_argument("--save-markdown", action="store_true")
    return parser.parse_args()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()

    if not args.path.exists():
        raise FileNotFoundError(f"PDF not found: {args.path}")

    images = pdf_to_images(args.path)
    ocr = OCRPass(
        model=args.model,
        model_path=args.model_path,
        device=args.device,
        cache_dir=args.cache_dir,
    )
    markdown = ocr.extract_markdown(
        images,
        doc_id=args.path.stem,
        save_markdown=args.save_markdown,
    )
    print(markdown)


if __name__ == "__main__":
    main()
