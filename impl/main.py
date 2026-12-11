import argparse
import logging
import time

from pathlib import Path

from .utils.utils import (
    load_split,
    build_prompt,
    pdf_to_images,
    save_prediction,
    save_metrics    
)
from .pipelines.single_pass import SinglePassPipeline
logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--category", choices=["single_pass", "ocr_llm"], required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--device", default="GPU", choices=["CPU", "GPU", "NPU"])
    p.add_argument("--split", default="short", choices=["short", "medium", "long"])
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--limit", type=int, default=None, help="Process only first N docs")
    p.add_argument("--warmup", type=int, default=1, help="Warmup runs before measurement")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--metrics", action="store_true", help="Save per-document performance metrics")
    p.add_argument(
        "--data-root",
        default="thesis/ExtractBench/data/",
        help="Directory containing the ExtractBench PDFs",
    )
    return p.parse_args()


def main():
    start = time.time()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    
    # 1. Load the split to run
    docs = load_split(args.split, limit=args.limit, data_root=args.data_root)
    
    # 2. instantiate pipeline
    if args.category == 'single_pass':
        pipe = SinglePassPipeline(args.model_path, args.device)
    else:
        pass # implement ocr + llm pipeline here
    
    if args.warmup > 0:
        dummy_prompt = "Return an empty JSON object: {}"
        for _ in range(args.warmup):
            pipe.extract(images=pdf_to_images(docs[0]['pdf_path']),
                         schema_prompt=dummy_prompt,
                         max_new_tokens=16)  # WARMUP
        print(f"Warmup done ({args.warmup} run(s))")
    
    from pyJoules.device.rapl_device import RaplPackageDomain, RaplUncoreDomain
    from pyJoules.energy_meter import EnergyContext
    from pyJoules.handler.csv_handler import CSVHandler

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    energy_csv = CSVHandler(str(output_dir / "energy.csv"))
    domains = [RaplPackageDomain(0), RaplUncoreDomain(0)]
    # --- Measurement loop ---

    for index, doc in enumerate(docs, start=1):
        logger.info("Starting document %d/%d: %s", index, len(docs), doc["id"])
        with EnergyContext(
            handler=energy_csv,
            domains=domains,
            start_tag=doc["id"],
        ):
            schema = doc['schema']
            images = pdf_to_images(doc['pdf_path'])
            pred, metrics = pipe.extract(
                images=images,
                schema_prompt=build_prompt(schema),
                max_new_tokens=args.max_new_tokens,
            )
            save_prediction(args.output_dir, doc['id'], pred)
            if args.metrics:
                save_metrics(args.output_dir, doc['id'], metrics)
        logger.info("Completed document %d/%d: %s", index, len(docs), doc["id"])

    energy_csv.save_data()
    end = time.time()
    logger.info(f"Total time: {end - start:.2f} seconds")
    
if __name__ == "__main__":
    main()

# this main should take from me a 
# category: single vs modular
# model_path: model_path
# schema-path: schema that should be used
# device: CPU or GPU
# split: which documents to use from extractbench : S,M,L
# max_new_tokens
# limit: how much data to use
# output_dir: results placement