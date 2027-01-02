import argparse
import logging
import time
import csv
import multiprocessing as mp

from pathlib import Path

from .utils.utils import (
    load_split,
    build_prompt,
    pdf_to_images,
    save_prediction,
    save_metrics,
)
from .pipelines.single_pass import SinglePassPipeline
from .pipelines.ocr_llm import OCRLLMPipeline

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--category", choices=["single_pass", "ocr_llm"], required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument(
        "--ocr-model",
        choices=["minicpmocr", "glmocr"],
        help="OCR backend used by the ocr_llm pipeline",
    )
    p.add_argument(
        "--ocr-model-path",
        help="Path to the OpenVINO-exported OCR model used by ocr_llm",
    )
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
        "--save-markdown",
        action="store_true",
        help="Save OCR markdown files in the OCR cache directory",
    )
    p.add_argument(
        "--metrics", action="store_true", help="Save per-document performance metrics"
    )
    p.add_argument(
        "--data-root",
        default="thesis/ExtractBench/data/",
        help="Directory containing the ExtractBench PDFs",
    )
    args = p.parse_args()
    if args.category == "ocr_llm":
        if not args.ocr_model:
            p.error("--ocr-model is required when --category=ocr_llm")
        if not args.ocr_model_path:
            p.error("--ocr-model-path is required when --category=ocr_llm")
    return args


def save_error(output_dir, doc_id, error):
    error_path = Path(output_dir) / "errors.csv"
    write_header = not error_path.exists()

    with error_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["document_id", "error"])
        if write_header:
            writer.writeheader()
        writer.writerow({"document_id": doc_id, "error": error})


def worker_main(
    conn,
    model_path,
    device,
    category,
    ocr_model=None,
    ocr_model_path=None,
):
    try:
        if category == "single_pass":
            pipe = SinglePassPipeline(model_path, device)
        elif category == "ocr_llm":
            pipe = OCRLLMPipeline(
                ocr_model=ocr_model,
                ocr_model_path=ocr_model_path,
                llm_model_path=model_path,
                device=device,
            )
        else:
            raise ValueError(f"Unsupported pipeline category: {category}")
    except Exception as exc:
        try:
            conn.send(("startup_error", str(exc)))
        finally:
            conn.close()
        return

    try:
        conn.send(("ready", None))
        while True:
            request = conn.recv()

            if request is None:
                break

            document_id = request["doc_id"]
            try:
                extraction_args = {
                    "images": request["images"],
                    "schema_prompt": request["schema_prompt"],
                    "max_new_tokens": request["max_new_tokens"],
                }
                if category == "ocr_llm":
                    extraction_args["doc_id"] = document_id
                    extraction_args["save_markdown"] = request.get(
                        "save_markdown",
                        False,
                    )
                prediction, metrics = pipe.extract(**extraction_args)
                conn.send(("result", document_id, prediction, metrics))
            except Exception as exc:
                conn.send(("extraction_error", document_id, str(exc)))
    except EOFError:
        pass
    finally:
        conn.close()


class WorkerProcessError(RuntimeError):
    pass


def stop_worker(process, conn, graceful=True):
    if graceful and process.is_alive():
        try:
            conn.send(None)
        except (BrokenPipeError, EOFError, OSError):
            pass

        process.join(timeout=5)

    if process.is_alive():
        process.terminate()
        process.join(timeout=5)

    if process.is_alive():
        process.kill()
        process.join()

    conn.close()


def start_worker(
    ctx,
    model_path,
    device,
    category,
    ocr_model=None,
    ocr_model_path=None,
):
    parent_conn, worker_conn = ctx.Pipe()
    process = ctx.Process(
        target=worker_main,
        args=(
            worker_conn,
            model_path,
            device,
            category,
            ocr_model,
            ocr_model_path,
        ),
    )
    process.start()
    worker_conn.close()

    try:
        startup_response = parent_conn.recv()
    except EOFError as exc:
        process.join()
        parent_conn.close()
        raise WorkerProcessError("Worker exited during startup") from exc

    if startup_response[0] == "startup_error":
        process.join()
        parent_conn.close()
        raise RuntimeError(f"Worker startup failed: {startup_response[1]}")

    if startup_response[0] != "ready":
        stop_worker(process, parent_conn, graceful=False)
        raise WorkerProcessError(
            f"Unexpected worker startup response: {startup_response!r}"
        )

    return process, parent_conn


def run_worker_request(process, conn, request, timeout_seconds):
    try:
        conn.send(request)
    except (BrokenPipeError, EOFError, OSError) as exc:
        raise WorkerProcessError("Could not send request to worker") from exc

    if not conn.poll(timeout_seconds):
        if not process.is_alive():
            raise WorkerProcessError("Worker exited before responding")
        raise TimeoutError(
            f"Extraction exceeded {timeout_seconds} seconds"
        )

    try:
        response = conn.recv()
    except EOFError as exc:
        raise WorkerProcessError("Worker exited before responding") from exc

    if not isinstance(response, tuple) or len(response) < 2:
        raise WorkerProcessError(f"Invalid worker response: {response!r}")

    status, document_id = response[:2]
    if document_id != request["doc_id"]:
        raise WorkerProcessError(
            f"Worker returned a response for unexpected document {document_id}"
        )

    if status == "result" and len(response) == 4:
        return response[2], response[3]

    if status == "extraction_error" and len(response) == 3:
        raise RuntimeError(response[2])

    raise WorkerProcessError(f"Unexpected worker response: {response!r}")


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

    ctx = mp.get_context("spawn")
    worker_process = None
    worker_conn = None

    try:
        worker_process, worker_conn = start_worker(
            ctx,
            args.model_path,
            args.device,
            args.category,
            args.ocr_model,
            args.ocr_model_path,
        )

        if args.warmup > 0 and docs:
            dummy_prompt = "Return an empty JSON object: {}"
            warmup_images = pdf_to_images(docs[0]["pdf_path"])
            warmup_completed = True

            for warmup_index in range(args.warmup):
                warmup_request = {
                    "doc_id": f"__warmup__{warmup_index}",
                    "images": warmup_images,
                    "schema_prompt": dummy_prompt,
                    "max_new_tokens": 16,
                }
                try:
                    run_worker_request(
                        worker_process,
                        worker_conn,
                        warmup_request,
                        args.generation_timeout_seconds,
                    )
                except TimeoutError:
                    logger.warning("Warmup timed out; restarting worker")
                    stop_worker(worker_process, worker_conn, graceful=False)
                    worker_process, worker_conn = start_worker(
                        ctx,
                        args.model_path,
                        args.device,
                        args.category,
                        args.ocr_model,
                        args.ocr_model_path,
                    )
                    warmup_completed = False
                    break

            if warmup_completed:
                print(f"Warmup done ({args.warmup} run(s))")

        for index, doc in enumerate(docs, start=1):
            logger.info("Starting document %d/%d: %s", index, len(docs), doc["id"])

            try:
                images = pdf_to_images(doc["pdf_path"])
                schema_prompt = build_prompt(doc["schema"])
                logger.info(
                    "Document %s: pages=%d prompt_chars=%d",
                    doc["id"], len(images), len(schema_prompt),
                )
                request = {
                    "doc_id": doc["id"],
                    "images": images,
                    "schema_prompt": schema_prompt,
                    "max_new_tokens": args.max_new_tokens,
                    "save_markdown": args.save_markdown,
                }

                with EnergyContext(
                    handler=energy_csv,
                    domains=domains,
                    start_tag=doc["id"],
                ):
                    prediction, metrics = run_worker_request(
                        worker_process,
                        worker_conn,
                        request,
                        args.generation_timeout_seconds,
                    )

                save_prediction(output_dir, doc["id"], prediction)

                if args.metrics:
                    save_metrics(output_dir, doc["id"], metrics)
                logger.info(
                    "Document %s completed: pages=%d prompt_chars=%d",
                    doc["id"], len(images), len(schema_prompt),
                )
            except TimeoutError:
                logger.warning("Generation timeout: %s", doc["id"])
                stop_worker(worker_process, worker_conn, graceful=False)
                worker_process, worker_conn = start_worker(
                    ctx,
                    args.model_path,
                    args.device,
                    args.category,
                    args.ocr_model,
                    args.ocr_model_path,
                )
                save_error(output_dir, doc["id"], "Generation timeout")

            except WorkerProcessError as exc:
                logger.exception("Worker failed for document %s", doc["id"])
                stop_worker(worker_process, worker_conn, graceful=False)
                worker_process, worker_conn = start_worker(
                    ctx,
                    args.model_path,
                    args.device,
                    args.category,
                    args.ocr_model,
                    args.ocr_model_path,
                )
                save_error(output_dir, doc["id"], str(exc))

            except Exception as exc:
                logger.exception("Failed document %s", doc["id"])
                save_error(output_dir, doc["id"], str(exc))

    finally:
        try:
            if worker_process is not None and worker_conn is not None:
                stop_worker(worker_process, worker_conn)
        finally:
            energy_csv.save_data()

    logger.info("Total time: %.2f seconds", time.time() - start)


if __name__ == "__main__":
    main()
