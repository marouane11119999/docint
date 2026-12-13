import openvino as ov
import openvino_genai as ov_genai
import numpy as np
import logging
from PIL import Image


logger = logging.getLogger(__name__)

class SinglePassPipeline:
    def __init__(self, model_path: str, device: str="GPU"):
        # TODO: change this to argparse argument
        ov_config = {
            "GPU_ENABLE_LARGE_ALLOCATIONS": "YES",
            "CACHE_DIR": "ov_cache",
            "PERFORMANCE_HINT": "LATENCY",
        }
        self.pipe = ov_genai.VLMPipeline(model_path, device, **ov_config)
        logger.info(f"SinglePassPipeline initialized with model: {model_path}, device: {device}")

    def extract(self, images, schema_prompt: str, max_new_tokens: int  = 1024):
        tensors = [ov.Tensor(np.array(img)[None]) for img in images] # add batch dimension
        logger.info(f"Extracting from {len(tensors)} images")
        result = self.pipe.generate(schema_prompt,
                                    images=tensors,
                                    max_new_tokens=max_new_tokens,
                                    )
        logger.info(f"Extraction complete.")
        m = result.perf_metrics
        metrics = {
            "ttft_ms": m.get_ttft().mean,
            "tpot_ms": m.get_tpot().mean,
            "throughput_tokens_s": m.get_throughput().mean,
            "generate_ms": m.get_generate_duration().mean,
            "num_output_tokens": m.get_num_generated_tokens(),
        }
        return result.texts[0], metrics
        
