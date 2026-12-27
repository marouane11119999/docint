import openvino as ov
import openvino_genai as ov_genai
import numpy as np
import logging
import time


logger = logging.getLogger(__name__)


class GenerationTimeoutStreamer:
    def __init__(self, timeout_seconds: float):
        self.deadline = time.monotonic() + timeout_seconds
        self.timed_out = False

    def __call__(self, subword: str) -> bool:
        """
        Called by OpenVINO whenever a new output token is generated.

        Returns:
            False: Continue generation.
            True: Stop generation.
        """
        if time.monotonic() >= self.deadline:
            self.timed_out = True
            return True

        return False


class SinglePassPipeline:
    def __init__(self, model_path: str, device: str = "GPU"):
        # TODO: change this to argparse argument
        if device == "GPU":
            ov_config = {
                "CACHE_DIR": "ov_cache",
                "PERFORMANCE_HINT": "LATENCY",
            }

        else:
            ov_config = {}
        sc = ov_genai.SchedulerConfig()
        sc.cache_size = 0  # grow the KV cache as needed (num_kv_blocks stays 0)
        sc.dynamic_split_fuse = True  # process the prompt in chunks
        sc.max_num_batched_tokens = (
            512  # chunk size: smaller = less peak memory, maybe slower
        )
        sc.max_num_seqs = 1  # you run one document at a time
        sc.enable_prefix_caching = False  # avoids extra state checkpoints

        self.pipe = ov_genai.VLMPipeline(
            model_path, device, scheduler_config=sc, **ov_config
        )
        logger.info(
            f"SinglePassPipeline initialized with model: {model_path}, device: {device}"
        )

    def extract(
        self,
        images,
        schema_prompt: str,
        max_new_tokens: int = 16384,
        timeout_seconds: int = 600,
    ):
        tensors = [
            ov.Tensor(np.array(img)[None]) for img in images
        ]  # add batch dimension
        logger.info(f"Extracting from {len(tensors)} images")

        streamer = GenerationTimeoutStreamer(timeout_seconds)

        result = self.pipe.generate(
            schema_prompt,
            images=tensors,
            max_new_tokens=max_new_tokens,
            streamer=streamer,
        )
        if streamer.timed_out:
            raise TimeoutError(f"Generation exceeded {timeout_seconds} seconds")
        logger.info("Extraction complete.")
        m = result.perf_metrics
        metrics = {
            "ttft_ms": m.get_ttft().mean,
            "tpot_ms": m.get_tpot().mean,
            "throughput_tokens_s": m.get_throughput().mean,
            "generate_ms": m.get_generate_duration().mean,
            "num_output_tokens": m.get_num_generated_tokens(),
        }
        return result.texts[0], metrics
