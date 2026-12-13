"""Score one model on the final workbook family and the sealed general suite on one GPU node.

Run from the checkout root inside the pinned Inkling 2 vLLM image. It installs the pinned client libraries once under
--cache, downloads the model and the pinned general sources, serves the model with vLLM on one GPU, runs the 96 final
workbooks at --generation-seed and --seed and the sealed suite, then stops the server. Compare two models with
spreadsheets.paired over their --out folders.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())
PORT = 8000
READY_SECONDS = 20 * 60
FINAL_PROJECTS = 96
CONCURRENCY = 24
CLIENT_PINS = (
    "tml-renderers==0.5.1",
    "transformers==5.27.0",
    "tokenizers==0.23.3",
    "openpyxl==3.1.5",
    "formulas[excel]==1.3.4",
)
QUIET = {"HF_HUB_DISABLE_TELEMETRY": "1", "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}


def serve_args(model_dir, served_name):
    return [
        "vllm",
        "serve",
        str(model_dir),
        "--served-model-name",
        served_name,
        "--port",
        str(PORT),
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.9",
        "--moe-backend",
        "triton",
        "--reasoning-parser",
        "inkling",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "inkling",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        "--generation-config",
        "vllm",
    ]


def clients(model_dir, sealed, seed, generation_seed):
    """The workbook client, then the sealed general client, as python -m argument lists."""
    workbooks = ["spreadsheets.episodes", "--tokenizer", str(model_dir), "--split", "final"]
    workbooks += ["--generation-seed", str(generation_seed), "--first", "0", "--count", str(FINAL_PROJECTS)]
    workbooks += ["--seed", str(seed), "--concurrency", str(CONCURRENCY)]
    return [workbooks, ["spreadsheets.sealed", "--data", str(sealed), "--tokenizer", str(model_dir)]]


def log_paths(out):
    """Step logs, kept apart from the client-N result folders that spreadsheets.paired reads."""
    return {name: out / "logs" / f"{name}.log" for name in ("fetch", "verify", "server", "workbooks", "general")}


def require_outside(path):
    """Return the resolved path, or raise ValueError when it sits inside the checkout."""
    resolved = Path(path).resolve()
    if resolved.is_relative_to(ROOT):
        raise ValueError(f"Write {resolved} outside the checkout")
    return resolved


def resolve_model(model, revision):
    """A local directory as is, or a Hub snapshot at a pinned revision."""
    if Path(model).is_dir():
        return Path(model)
    if revision is None and model == PROTOCOL["base"]:
        revision = PROTOCOL["revision"]
    if revision is None:
        raise SystemExit("Pass --revision for a Hub model other than the protocol's base release")
    return Path(snapshot_download(model, revision=revision))


def _run(argv, log, env, cwd=ROOT):
    t0 = time.monotonic()
    with open(log, "w") as stream:
        rc = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=cwd).returncode
    return {"args": argv, "rc": rc, "seconds": round(time.monotonic() - t0, 1), "log": str(log)}


def _install_clients(cache, env):
    """Install the client pins once into cache/client, apart from the server's own packages."""
    target = cache / "client"
    if not (target / ".installed").exists():
        argv = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--target", str(target), *CLIENT_PINS]
        argv += ["-r", str(Path(__file__).with_name("requirements-general.txt"))]
        record = _run(argv, cache / "client-install.log", env)
        if record["rc"]:
            raise RuntimeError(f"Installing the client pins failed; see {record['log']}")
        (target / ".installed").write_text(json.dumps(record))
    return target


def _wait_ready(server, deadline):
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with {server.returncode} before readiness")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError("vLLM missed its readiness deadline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub ID or local directory of a model vLLM can serve")
    parser.add_argument("--revision", help="Hub revision; defaults to the pinned release for the base model")
    parser.add_argument("--seed", type=int, required=True, help="inference seed")
    parser.add_argument("--generation-seed", type=int, default=PROTOCOL["generation_seeds"]["final"])
    parser.add_argument("--out", type=Path, required=True, help="new folder outside the checkout")
    parser.add_argument("--cache", type=Path, default=Path("/tmp/halo-spreadsheets"), help="reused between runs")
    args = parser.parse_args()
    out, cache = require_outside(args.out), require_outside(args.cache)
    out.mkdir(parents=True, exist_ok=False)
    cache.mkdir(parents=True, exist_ok=True)
    logs = log_paths(out)
    logs["server"].parent.mkdir()
    env = {**os.environ, **QUIET}
    model_dir = resolve_model(args.model, args.revision)
    sealed = cache / "sealed"
    lib = _install_clients(cache, env)
    client_env = {**env, "PYTHONPATH": os.pathsep.join(map(str, (lib, ROOT, sealed / "checker")))}
    record = {"model": args.model, "revision": args.revision, "model_dir": str(model_dir), "steps": []}
    for name, argv in (
        ("fetch", ["spreadsheets.general_files", str(sealed)]),
        ("verify", ["spreadsheets.general", str(sealed), "--tokenizer", str(model_dir)]),
    ):
        step = _run([sys.executable, "-m", *argv], logs[name], client_env | {"HF_HUB_OFFLINE": "1"})
        record["steps"].append(step)
        if step["rc"]:
            raise RuntimeError(f"The sealed suite failed to {name}; see {step['log']}")
    record["serve"] = serve_args(model_dir, Path(args.model).name)
    start = time.monotonic()
    with open(logs["server"], "w") as log:
        server = subprocess.Popen(record["serve"], stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            _wait_ready(server, start + READY_SECONDS)
            record["ready_seconds"] = round(time.monotonic() - start, 1)
            served = client_env | {"VLLM_SERVER_URL": f"http://127.0.0.1:{PORT}"}
            names = ("workbooks", "general")
            for index, argv in enumerate(clients(model_dir, sealed, args.seed, args.generation_seed)):
                argv = [sys.executable, "-m", *argv, "--out", str(out / f"client-{index}")]
                record["steps"].append(_run(argv, logs[names[index]], served))
                (out / "run.json").write_text(json.dumps(record, indent=1))
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
    record["total_seconds"] = round(time.monotonic() - start, 1)
    (out / "run.json").write_text(json.dumps(record, indent=1))
    failed = [s["log"] for s in record["steps"] if s["rc"]]
    for index in range(2):
        summary = out / f"client-{index}" / "summary.json"
        if summary.exists():
            sys.stdout.write(summary.read_text() + "\n")
    if failed:
        raise SystemExit(f"Failed steps: {failed}")


if __name__ == "__main__":
    main()
