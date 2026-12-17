import argparse
import logging
import multiprocessing as mp
import time
import traceback
import csv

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


def _single_pass_worker(connection, model_path, device, warmup, warmup_pdf_path):
    '''
    Worker function for the single-pass pipeline. 
    This function runs in a separate process and handles 
    the extraction of information from documents using the SinglePassPipeline.
    '''
    try:
        # Initialize the SinglePassPipeline with the provided model path and device
        pipe = SinglePassPipeline(model_path, device)
        if warmup > 0:
            dummy_prompt = "Return an empty JSON object: {}"
            for _ in range(warmup):
                pipe.extract(
                    images=pdf_to_images(warmup_pdf_path),
                    schema_prompt=dummy_prompt,
                    max_new_tokens=16,
                )
        # Signal that the worker is ready to receive requests after warmup
        connection.send(("ready",))
    except Exception:
        # if init fails, send the error back to the parent process and close the connection
        connection.send(("error", traceback.format_exc()))
        connection.close()
        return

    try:
        while True:
            request = connection.recv()
            if request is None: # we stop the worker by sending None
                break

            images, schema_prompt, max_new_tokens = request
            connection.send(("started",)) # signal that we started processing the request
            try:
                prediction, metrics = pipe.extract(
                    images=images,
                    schema_prompt=schema_prompt,
                    max_new_tokens=max_new_tokens,
                )
            except Exception: # if extraction fails, send the error back to the parent process
                connection.send(("error", traceback.format_exc()))
                return

            connection.send(("ok", prediction, metrics))
    except EOFError: # the parent process closed the connection, we exit the worker
        pass
    finally:
        connection.close()


def _start_single_pass_worker(args, warmup=0, warmup_pdf_path=None):
    '''
    this function manages the lifecycle of the single pass worker process
    starts the worker, waits for it to be ready, and returns the process and connection
    '''
    context = mp.get_context("spawn")
    parent_connection, child_connection = context.Pipe()
    process = context.Process(
        target=_single_pass_worker,
        args=(
            child_connection,
            args.model_path,
            args.device,
            warmup,
            warmup_pdf_path,
        ),
    )
    try:
        process.start()
    # if starting fails, close the connections and re-raise the exception
    # because the child process may not have started and thus may not have closed its end of the pipe
    except Exception: 
        parent_connection.close()
        child_connection.close()
        raise
    child_connection.close() # close the child connection in the parent process

    # check every 0.1 is ready whether a message is received from the child process 
    # or if the child process has exited, the child should send either a "ready" or "error" message
    while process.is_alive() and not parent_connection.poll(0.1):
        pass # if the process is still alive and no message is received, we keep waiting
    
    # if a message is not received and the child process has exited, the child process has likely failed so raise error 
    if not parent_connection.poll():
        exit_code = process.exitcode
        parent_connection.close() # close the parent connection before raising the error to avoid resource leaks
        raise RuntimeError(
            f"Single-pass worker exited during startup (exit code {exit_code})."
        )

    message = parent_connection.recv() # if a message is received, we check if it is "ready" or "error"
    if message[0] != "ready":
        _stop_single_pass_worker(process, parent_connection, terminate=True) # terminate the worker if it failed to start
        raise RuntimeError(f"Single-pass worker failed to start:\n{message[1]}")

    return process, parent_connection # return the process and the parent connection to the caller for further communication with the worker


def _wait_for_worker(process, connection, timeout_seconds):
    deadline = time.monotonic() + timeout_seconds

    while True:
        remaining = deadline - time.monotonic()

        try:
            if connection.poll(max(0, min(remaining, 0.1))):
                return connection.recv()
        except EOFError:
            raise RuntimeError(
                f"Worker connection closed unexpectedly "
                f"(exit code {process.exitcode}). "
                "The worker may have been killed, for example due to OOM."
            )

        if not process.is_alive():
            raise RuntimeError(
                f"Worker exited unexpectedly (exit code {process.exitcode}). "
                "An exit code of -9 commonly means it was killed by the OS."
            )

        if remaining <= 0:
            return None



def _stop_single_pass_worker(process, connection, terminate=False):
    if process.is_alive() and not terminate:
        try:
            connection.send(None)
        except (BrokenPipeError, EOFError, OSError):
            terminate = True

    if process.is_alive():
        if terminate:
            process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join()
    else:
        process.join()

    connection.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--category", choices=["single_pass", "ocr_llm"], required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--device", default="GPU", choices=["CPU", "GPU", "NPU"])
    p.add_argument("--split", default="short", choices=["short", "medium", "long"])
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument(
        "--generation-timeout-seconds",
        type=int,
        default=300,
        help="Skip a document if generation exceeds this many seconds",
    )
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
    
    # 1. Load the split to run
    docs = load_split(args.split, limit=args.limit, data_root=args.data_root)
    if args.category != "single_pass":
        raise NotImplementedError("The ocr_llm pipeline is not implemented yet.")
    if args.generation_timeout_seconds <= 0:
        raise ValueError("--generation-timeout-seconds must be greater than zero.")
    
    from pyJoules.device.rapl_device import RaplPackageDomain, RaplUncoreDomain
    from pyJoules.energy_meter import EnergyContext
    from pyJoules.handler.csv_handler import CSVHandler

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    energy_csv = CSVHandler(str(output_dir / "energy.csv"))
    # package for CPU and uncore for GPU
    domains = [RaplPackageDomain(0), RaplUncoreDomain(0)]
    # --- Measurement loop ---

    worker, worker_connection = _start_single_pass_worker(
        args,
        warmup=args.warmup,
        warmup_pdf_path=docs[0]["pdf_path"] if args.warmup > 0 else None,
    )
    if args.warmup > 0:
        print(f"Warmup done ({args.warmup} run(s))")

    try:
        for index, doc in enumerate(docs, start=1):
            if worker is None: 
                worker, worker_connection = _start_single_pass_worker(args)

            logger.info("Starting document %d/%d: %s", index, len(docs), doc["id"])
            with EnergyContext(
                handler=energy_csv,
                domains=domains,
                start_tag=doc["id"],
            ):
                try:
                    images = pdf_to_images(doc["pdf_path"])
                    worker_connection.send(
                        (images, build_prompt(doc["schema"]), args.max_new_tokens)
                    )

                    started = _wait_for_worker(
                        worker, worker_connection, args.generation_timeout_seconds
                    )

                    response = (
                        _wait_for_worker(
                            worker, worker_connection, args.generation_timeout_seconds
                        )
                        if started is not None and started[0] == "started"
                        else started
                    )

                except (RuntimeError, EOFError, BrokenPipeError, OSError) as exc:
                    error = str(exc)
                    logger.exception("Worker failed for document %s", doc["id"])
                    save_error(args.output_dir, doc["id"], error)

                    _stop_single_pass_worker(worker, worker_connection, terminate=True)
                    worker = None
                    worker_connection = None
                    continue


                if response is None:
                    logger.warning(
                        "Generation timed out after %d seconds for document %s; "
                        "skipping it.",
                        args.generation_timeout_seconds,
                        doc["id"],
                    )
                    save_error(args.output_dir, doc["id"], "time out")
                    
                    _stop_single_pass_worker(
                        worker, worker_connection, terminate=True
                    )
                    worker = None
                    worker_connection = None
                    continue

                if response[0] != "ok":
                    save_error(args.output_dir, doc["id"], response[1])
                    logger.error("Generation failed for document %s: %s", doc["id"], response[1])

                    _stop_single_pass_worker(worker, worker_connection)
                    worker = None
                    worker_connection = None
                    continue

                _, prediction, metrics = response
                save_prediction(args.output_dir, doc["id"], prediction)
                if args.metrics:
                    save_metrics(args.output_dir, doc["id"], metrics)
            logger.info("Completed document %d/%d: %s", index, len(docs), doc["id"])
    finally:
        if worker is not None:
            _stop_single_pass_worker(worker, worker_connection)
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