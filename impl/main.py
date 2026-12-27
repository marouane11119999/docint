import argparse
import logging
import time
import csv

from pathlib import Path

from .utils.utils import (
    load_split,
    build_prompt,
    pdf_to_images,
    save_prediction,
    save_metrics,
)
from .pipelines.single_pass import SinglePassPipeline

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--category", choices=["single_pass", "ocr_llm"], required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--device", default="GPU", choices=["CPU", "GPU", "NPU"])
    p.add_argument("--split", default="short", choices=["short", "medium", "long"])
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument(
        "--generation-timeout-seconds",
        type=int,
        default=300,
        help="Skip a document if generation exceeds this many seconds",
    )
    p.add_argument("--limit", type=int, default=None, help="Process only first N docs")
    p.add_argument(
        "--warmup", type=int, default=1, help="Warmup runs before measurement"
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--metrics", action="store_true", help="Save per-document performance metrics"
    )
    p.add_argument(
        "--data-root",
        default="thesis/ExtractBench/data/",
        help="Directory containing the ExtractBench PDFs",
    )
    return p.parse_args()


def save_error(output_dir, doc_id, error):
    error_path = Path(output_dir) / "errors.csv"
    write_header = not error_path.exists()

    with error_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["document_id", "error"])
        if write_header:
            writer.writeheader()
        writer.writerow({"document_id": doc_id, "error": error})


def main():
    start = time.time()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    args = parse_args()

    docs = load_split(
        args.split,
        limit=args.limit,
        data_root=args.data_root,
    )

    if args.category != "single_pass":
        raise NotImplementedError("The ocr_llm pipeline is not implemented yet.")

    from pyJoules.device.rapl_device import (
        RaplPackageDomain,
        RaplUncoreDomain,
    )
    from pyJoules.energy_meter import EnergyContext
    from pyJoules.handler.csv_handler import CSVHandler

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    energy_csv = CSVHandler(str(output_dir / "energy.csv"))

    domains = [
        RaplPackageDomain(0),
        RaplUncoreDomain(0),
    ]

    # Load model once
    pipe = SinglePassPipeline(args.model_path, args.device)

    # Warmup
    if args.warmup > 0 and docs:
        dummy_prompt = "Return an empty JSON object: {}"
        warmup_images = pdf_to_images(docs[0]["pdf_path"])

        for _ in range(args.warmup):
            pipe.extract(
                images=warmup_images,
                schema_prompt=dummy_prompt,
                max_new_tokens=16,
                timeout_seconds=args.generation_timeout_seconds,
            )

        print(f"Warmup done ({args.warmup} run(s))")

    # Process documents sequentially
    try:
        for index, doc in enumerate(docs, start=1):
            logger.info("Starting document %d/%d: %s", index, len(docs), doc["id"])

            try:
                images = pdf_to_images(doc["pdf_path"])
                schema_prompt = build_prompt(doc["schema"])

                with EnergyContext(
                    handler=energy_csv,
                    domains=domains,
                    start_tag=doc["id"],
                ):
                    prediction, metrics = pipe.extract(
                        images=images,
                        schema_prompt=schema_prompt,
                        max_new_tokens=args.max_new_tokens,
                        timeout_seconds=args.generation_timeout_seconds,
                    )

                save_prediction(output_dir, doc["id"], prediction)

                if args.metrics:
                    save_metrics(output_dir, doc["id"], metrics)

            except TimeoutError:
                logger.warning("Generation timeout: %s", doc["id"])
                save_error(output_dir, doc["id"], "Generation timeout")
                continue

            except Exception as exc:
                logger.exception("Failed document %s", doc["id"])
                save_error(output_dir, doc["id"], str(exc))
                continue

    finally:
        energy_csv.save_data()

    logger.info("Total time: %.2f seconds", time.time() - start)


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
