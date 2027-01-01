import logging
from pathlib import Path

import numpy as np
from paddleocr_vl_openvino.paddleocr_vl_pipeline import PaddleOCRVL
from PIL import Image

logger = logging.getLogger(__name__)


class OCRPass:
    def __init__(
        self,
        device: str = "GPU",
        layout_model_path: str | None = None,
        vlm_model_path: str | None = None,
        cache_dir: str | Path = "cache_md",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.pipe = PaddleOCRVL(
            layout_model_path=layout_model_path,
            vlm_model_path=vlm_model_path,
            vlm_device=device,
            layout_device=device,
            layout_precision="fp16",
            vision_int8_quant=True,
            llm_int8_compress=True,
            llm_int8_quant=True,
            llm_int4_compress=False,
        )
        logger.info(f"OCRPass initialized on device: {device}")

    def extract_markdown(
        self,
        images: str | Path | Image.Image | list[Image.Image],
        doc_id: str | None = None,
    ) -> str:
        if isinstance(images, (str, Path)):
            path = Path(images)
            key = doc_id or path.stem
            inputs = str(path)
            logger.info(f"Running OCRPass on {path}")
        elif isinstance(images, Image.Image):
            key = doc_id or "image"
            inputs = [self._image_to_array(images)]
            logger.info("Running OCRPass on 1 image")
        else:
            image_list = list(images)
            if not image_list:
                raise ValueError("No images provided to OCRPass")
            key = doc_id or "image"
            inputs = [self._image_to_array(image) for image in image_list]
            logger.info(f"Running OCRPass on {len(inputs)} images")

        out_path = self.cache_dir / f"{key}.md"

        markdown_pages = []
        for page_index, res in enumerate(self.pipe.predict(inputs)):
            md = getattr(res, "markdown", None)
            if isinstance(md, dict):
                md = md.get("markdown_texts", "")
            if md is None:
                fallback_path = self.cache_dir / f"{key}_{page_index}.md"
                res.save_to_markdown(save_path=str(fallback_path))
                md = (
                    fallback_path.read_text(encoding="utf-8")
                    if fallback_path.exists()
                    else ""
                )
            markdown_pages.append(md)

        md = "\n\n".join(markdown_pages)
        out_path.write_text(md, encoding="utf-8")

        logger.info(f"OCRPass complete for {key} ({len(md)} chars)")
        return md

    @staticmethod
    def _image_to_array(image: Image.Image) -> np.ndarray:
        # PaddleOCR-VL expects BGR numpy arrays, like cv2.imread output.
        rgb = np.asarray(image.convert("RGB"))
        return np.ascontiguousarray(rgb[:, :, ::-1])
