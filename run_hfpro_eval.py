"""Deploy & execute v3_calibrated_qwen3_fts5 on HF Pro ZeroGPU and save local report."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

from gradio_client import Client
from huggingface_hub import HfApi, get_token


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--space-id", default="emxea/aii-frontier-fts5-eval")
    parser.add_argument("--out-dir", default="kaggle_out_v5_hfpro")
    parser.add_argument("--eval-n", type=int, default=50)
    parser.add_argument("--max-mmlu", type=int, default=100000)
    parser.add_argument("--keep-running", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    space_dir = root / "hfpro_space"
    shutil.copy2(root / "frontier_fts5.py", space_dir / "frontier_fts5.py")

    api = HfApi()
    t0 = time.time()
    print(f"[1/5] Ensuring private ZeroGPU Space {args.space_id}...", flush=True)
    if not api.repo_exists(args.space_id, repo_type="space"):
        api.create_repo(
            repo_id=args.space_id,
            repo_type="space",
            space_sdk="gradio",
            space_hardware="zero-a10g",
            private=True,
            exist_ok=True,
        )
    print(f"[2/5] Uploading {space_dir}...", flush=True)
    api.upload_folder(
        folder_path=str(space_dir),
        repo_id=args.space_id,
        repo_type="space",
        commit_message="Deploy v3_calibrated_qwen3_fts5 ZeroGPU evaluator",
    )

    # Wake if paused/sleeping and wait for RUNNING stage
    rt = api.get_space_runtime(args.space_id)
    if str(rt.stage).upper() in {"PAUSED", "SLEEPING"}:
        api.restart_space(args.space_id)

    print("[3/5] Waiting for ZeroGPU Space build & startup...", flush=True)
    deadline = time.time() + 900
    last_stage = None
    while time.time() < deadline:
        rt = api.get_space_runtime(args.space_id)
        st = str(rt.stage)
        if st != last_stage:
            print(f"   stage={st} hw={rt.hardware}", flush=True)
            last_stage = st
        if "RUNNING" in st.upper():
            break
        if any(bad in st.upper() for bad in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR")):
            raise RuntimeError(f"Space failed with stage={st}")
        time.sleep(10)
    else:
        raise TimeoutError("Timed out waiting for Space RUNNING stage")

    print("[4/5] Running CPU prepare_index + ZeroGPU evals via gradio_client...", flush=True)
    client = Client(args.space_id, token=get_token())
    meta_raw = client.predict(args.eval_n, args.max_mmlu, api_name="/prepare_index")
    meta = json.loads(meta_raw)
    print(
        f"   index ready: total_facts={meta.get('total_facts')} db_mb={meta.get('db_file_mb')} "
        f"prep_sec={meta.get('prepare_sec')}",
        flush=True,
    )

    benchmarks = {}
    gpu_name = "ZeroGPU"
    device_name = "cuda:0"
    for mid in ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"):
        print(f"   evaluating {mid} on ZeroGPU...", flush=True)
        ev_raw = client.predict(mid, api_name="/eval_model")
        ev = json.loads(ev_raw)
        gpu_name = ev.get("gpu_name", gpu_name)
        device_name = ev.get("device", device_name)
        benchmarks[mid] = ev["results"]
        print(f"   finished {mid} on {gpu_name} in {ev.get('eval_sec')}s", flush=True)

    report = {
        "version": "v5_multihop_logitgap_qwen3_fts5",
        "backend": "hfpro_zerogpu",
        "space_id": args.space_id,
        "device": device_name,
        "gpu_name": gpu_name,
        "elapsed_sec": round(time.time() - t0, 2),
        "sqlite_fts5": {
            "total_facts": meta["total_facts"],
            "total_raw_text_bytes": meta["total_raw_text_bytes"],
            "db_file_bytes": meta["db_file_bytes"],
            "db_file_mb": meta["db_file_mb"],
            "bytes_per_fact": meta["bytes_per_fact"],
            "source_counts": meta["source_counts"],
            "ingest_stats": meta["ingest_stats"],
            "query_latency": meta["query_latency"],
        },
        "benchmarks": benchmarks,
    }
    report["report_sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "frontier_fts5_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[5/5] Saved {out_file} (sha256={report['report_sha256'][:16]}...)", flush=True)

    if not args.keep_running:
        api.pause_space(args.space_id)
        print(f"Paused {args.space_id} cleanly.", flush=True)


if __name__ == "__main__":
    main()
