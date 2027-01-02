import logging
from pathlib import Path

from PIL import Image

from .single_pass import SinglePassPipeline

logger = logging.getLogger(__name__)

OCR_PROMPTS = {
    "minicpmocr": "Please transcribe all text in this image as Markdown.",
    "glmocr": "Text Recognition:",
}


class OCRPass:
    def __init__(
        self,
        model: str,
        model_path: str,
        device: str = "GPU",
        cache_dir: str | Path = "cache_md",
    ):
        if model not in OCR_PROMPTS:
            raise ValueError(
                f"Unsupported OCR model {model!r}; "
                f"choose from {', '.join(OCR_PROMPTS)}"
            )

        self.model = model
        self.pipe = SinglePassPipeline(model_path, device)
        self.cache_dir = Path(cache_dir)
        logger.info("OCRPass initialized with %s on device: %s", model, device)

    def extract_markdown(
        self,
        images: list[Image.Image],
        doc_id: str | None = None,
        save_markdown: bool = False,
    ) -> str:
        if not images:
            raise ValueError("No images provided to OCRPass")

        markdown_pages = []
        for image in images:
            markdown, _ = self.pipe.extract(
                images=[image.convert("RGB")],
                schema_prompt=OCR_PROMPTS[self.model],
            )
            markdown_pages.append(markdown)

        markdown = "\n\n".join(markdown_pages)
        key = doc_id or "image"
        if save_markdown:
            filename = str(key).replace("/", "__").replace("\\", "__")
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            (self.cache_dir / f"{filename}.md").write_text(
                markdown,
                encoding="utf-8",
            )
        logger.info("OCRPass complete for %s (%d chars)", key, len(markdown))
        return markdown


class OCRLLMPipeline:
    def __init__(
        self,
        ocr_model: str,
        ocr_model_path: str,
        llm_model_path: str,
        device: str = "GPU",
        cache_dir: str | Path = "cache_md",
    ):
        self.ocr = OCRPass(
            model=ocr_model,
            model_path=ocr_model_path,
            device=device,
            cache_dir=cache_dir,
        )
        self.llm = SinglePassPipeline(llm_model_path, device)

    def extract(
        self,
        images: list[Image.Image],
        schema_prompt: str,
        max_new_tokens: int = 16384,
        doc_id: str | None = None,
        save_markdown: bool = False,
    ):
        ocr_text = self.ocr.extract_markdown(
            images,
            doc_id=doc_id,
            save_markdown=save_markdown,
        )
        prompt = (
            f"{schema_prompt}\n\n"
            "Use the OCR text below as the document source for extraction. "
            "Do not infer information that is not present in the OCR text.\n\n"
            f"OCR text:\n{ocr_text}"
        )
        return self.llm.extract(
            images=[],
            schema_prompt=prompt,
            max_new_tokens=max_new_tokens,
        )
