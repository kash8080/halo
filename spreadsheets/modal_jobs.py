"""Modal jobs for Inkling-2-Mini episode sampling, Halo SFT, the streaming merge, serving and development evals.

Images are pinned by digest. Every function runs with retries=0 and max_containers=1, a hard timeout and,
for servers, an independent readiness deadline. Outputs go to the `halo-mini-repair` Volume.
"""

import filecmp
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import modal
import yaml
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent
HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:3defddf3fa00265119fd36cb1914f045ac9ea94c78027fb5acd050e0c30eb112"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:e7e4b3399dda2351045e8a253833d5fd26738169c31fca7148e9138f3c0c63d2"
MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
MOUNT = "/mnt/halo"
RELEASE = f"{MOUNT}/models/mini-{REVISION[:7]}"
CLIENT_LIB = "/opt/client-lib"
ENGINE_PINS = "openpyxl==3.1.5 'formulas[excel]==1.3.4'"
GENERAL_REQUIREMENTS = "/opt/requirements-general.txt"
CLIENT_PINS = f"tml-renderers==0.5.1 transformers==5.27.0 tokenizers==0.23.3 {ENGINE_PINS} -r {GENERAL_REQUIREMENTS}"
READY_SECONDS = 20 * 60
CONFIGS = Path("/opt/src/spreadsheets/configs")
PORT = 8000
SEALED = f"{MOUNT}/data/sealed"

CANDIDATE_SEEDS = (401, 409, 419, 421)
EPOCHS = 2
SAVES = 3

# The participant froze these two endpoints for the final comparison. Nothing else may open the final family.
FINAL_ENDPOINTS = {"stock": RELEASE, "ckpt-354": f"{MOUNT}/runs/s6r2/merge/checkpoint-354/model"}
FINAL_PROJECTS = 96
FINAL_CONTAINERS = 6
REHEARSAL_CONTAINERS = 3
RELEASE_REPO = "kash8080/Inkling-2-Mini-sheet-repair"
RELEASE_ADAPTER = f"{MOUNT}/runs/s6r2/train/ckpt/checkpoint-354"

app = modal.App("halo-mini-repair")
volume = modal.Volume.from_name("halo-mini-repair", create_if_missing=True, version=2)
ENV = {
    "HF_HOME": f"{MOUNT}/hf",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "TMPDIR": "/tmp",
}
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # Copied at build time: the module also imports inside the container, where only the image's files exist.
    .add_local_file(ROOT / "requirements-general.txt", GENERAL_REQUIREMENTS, copy=True)
    .run_commands(f"python3 -m pip install --no-cache-dir --target {CLIENT_LIB} {CLIENT_PINS}")
    .env({**ENV, "VLLM_SERVER_DEV_MODE": "0", "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"})
    .add_local_dir(ROOT, "/opt/src/spreadsheets", ignore=["__pycache__"])
    .add_local_dir(ROOT.parent / "tests/cpu/spreadsheets", "/opt/src/grader_tests", ignore=["__pycache__"])
)
# The judges' serving setup: the pinned image and the checkout, nothing preinstalled.
judge_vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .env({**ENV, "HF_HOME": "/tmp/hf"})
    .add_local_dir(ROOT, "/opt/src/spreadsheets", ignore=["__pycache__"])
)
halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            **ENV,
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "HALO_DATA_ROOT": MOUNT,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        }
    )
    .add_local_dir(ROOT, "/opt/src/spreadsheets", ignore=["__pycache__"])
)
LIMITS = {"retries": 0, "max_containers": 1, "volumes": {MOUNT: volume}}


def _sh(command, **kwargs):
    result = subprocess.run(command, shell=True, capture_output=True, text=True, **kwargs)
    return {"cmd": command, "rc": result.returncode, "out": result.stdout[-4000:], "err": result.stderr[-4000:]}


def _host():
    return [
        _sh(c)
        for c in (
            "nproc",
            "free -g",
            "df -h / /tmp " + MOUNT,
            "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv",
        )
    ]


def _client_env():
    return {**os.environ, "PYTHONPATH": f"{CLIENT_LIB}:/opt/src:{SEALED}/checker"}


@app.function(image=vllm_image, cpu=2, memory=8192, timeout=20 * 60, **LIMITS)
def probe_vllm_image():
    """CPU only: the server stack and the separate client stack both import."""
    checks = _host() + [
        _sh("env | grep -E '^(PYTHONPATH|VLLM_|HF_)' | sort"),
        _sh("python3 -c 'import vllm, modal, sys; print(vllm.__version__, modal.__version__, sys.version)'"),
        _sh("python3 -c 'import transformers; print(transformers.__version__)'"),
    ]
    script = (
        "import tml_renderers.renderers, transformers, formulas, openpyxl, torch, spreadsheets.grading; "
        "print(transformers.__version__, torch.__version__)"
    )
    result = subprocess.run(["python3", "-c", script], env=_client_env(), capture_output=True, text=True)
    checks.append(
        {"cmd": "client imports", "rc": result.returncode, "out": result.stdout, "err": result.stderr[-4000:]}
    )
    return checks


@app.function(image=vllm_image, cpu=4, memory=16384, timeout=30 * 60, **LIMITS)
def grader_tests():
    """CPU only: the spreadsheet tests, grader and recalculation engine inside the serving image's client stack."""
    # The isolated engine verifier runs with -I and cannot import dependencies from PYTHONPATH.
    python = "/tmp/grader-env/bin/python"
    install = _sh(
        f"python3 -m venv --system-site-packages /tmp/grader-env && "
        f"{python} -m pip install --no-cache-dir pytest==9.2.0 modal==1.6.2 {ENGINE_PINS}"
    )
    if install["rc"]:
        raise RuntimeError(install["err"])
    tests = subprocess.run(
        [
            python,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-W",
            "ignore::pytest.PytestUnknownMarkWarning",
            "/opt/src/grader_tests",
        ],
        env=_client_env(),
        cwd="/opt/src",
        capture_output=True,
        text=True,
    )
    return [
        install | {"out": install["out"][-500:]},
        {
            "cmd": "pytest grader_tests",
            "rc": tests.returncode,
            "out": tests.stdout[-6000:],
            "err": tests.stderr[-3000:],
        },
    ]


@app.function(image=halo_image, cpu=2, memory=8192, timeout=20 * 60, **LIMITS)
def probe_halo_image():
    """CPU only: Halo, PEFT and the merge tool import in the training image."""
    return _host() + [
        _sh(
            "python -c 'import halo, torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__)'"
        ),
        _sh("python /workspace/scripts/after_training/merge_peft_adapters.py --help | head -40"),
        _sh(
            "cd /workspace && git log -1 --format=%H 2>/dev/null; cat /workspace/VERSION 2>/dev/null; pip show whitehalo 2>/dev/null | head -2"
        ),
    ]


@app.function(image=vllm_image, cpu=4, memory=16384, timeout=20 * 60, **LIMITS)
def prepare_sealed():
    """CPU only: fetch the pinned sealed sources, then verify the suite, its token inputs and the IFEval checker."""
    env = _client_env()
    checks = [
        _run_logged(
            ["python3", "-m", "spreadsheets.general_files", SEALED], "/tmp/fetch.log", env=env, cwd="/opt/src"
        ),
        _run_logged(
            ["python3", "-m", "spreadsheets.general", SEALED, "--tokenizer", RELEASE],
            "/tmp/manifest.log",
            env=env | {"HF_HUB_OFFLINE": "1"},
            cwd="/opt/src",
        ),
        _run_logged(
            ["python3", "-c", "from instruction_following_eval import evaluation_lib; print('checker ok')"],
            "/tmp/checker.log",
            env=env,
            cwd="/opt/src",
        ),
    ]
    volume.commit()
    return checks


@app.function(image=vllm_image, cpu=4, memory=16384, timeout=40 * 60, **LIMITS)
def download_release():
    """Snapshot the pinned public release into the Volume and record file hashes."""
    start = time.monotonic()
    snapshot_download(MODEL, revision=REVISION, local_dir=RELEASE)
    seconds = time.monotonic() - start
    sizes = {p.name: p.stat().st_size for p in Path(RELEASE).iterdir() if p.is_file()}
    small = [n for n, s in sizes.items() if s < 200_000_000]
    hashes = _sh(f"cd {RELEASE} && sha256sum " + " ".join(shlex.quote(n) for n in sorted(small)))
    volume.commit()
    return {"seconds": round(seconds, 1), "sizes": sizes, "hashes": hashes["out"]}


def _serve_args(model_dir, served_name):
    return [
        "vllm",
        "serve",
        model_dir,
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


def _gpu_sampler(path, stop):
    with open(path, "a") as stream:
        while not stop.is_set():
            out = subprocess.run(
                "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits",
                shell=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            stream.write(json.dumps({"t": round(time.time(), 1), "gpu": out}) + "\n")
            stream.flush()
            stop.wait(5)


def _serve(model_dir, label, run_id, clients):
    """Serve one checkpoint, run each client in turn against it, stop the server and keep every log on the Volume."""
    out = Path(MOUNT) / "runs" / run_id / label
    out.mkdir(parents=True, exist_ok=False)
    record = {
        "label": label,
        "model_dir": model_dir,
        "image": VLLM_IMAGE,
        "host": _host(),
        "args": _serve_args(model_dir, label),
        "clients": [],
    }
    stop = threading.Event()
    sampler = threading.Thread(target=_gpu_sampler, args=(out / "gpu.jsonl", stop), daemon=True)
    sampler.start()
    start = time.monotonic()
    with open(out / "server.log", "w") as log:
        server = subprocess.Popen(record["args"], stdout=log, stderr=subprocess.STDOUT)
        try:
            _wait_ready(server, start + READY_SECONDS)
            record["ready_seconds"] = round(time.monotonic() - start, 1)
            (out / "run.json").write_text(json.dumps(record, indent=1))
            volume.commit()
            env = {**_client_env(), "VLLM_SERVER_URL": f"http://127.0.0.1:{PORT}"}
            for index, client_args in enumerate(clients):
                t0 = time.monotonic()
                client = subprocess.run(
                    ["python3", "-m", *client_args, "--out", str(out / f"client-{index}")],
                    env=env,
                    cwd="/opt/src",
                    capture_output=True,
                    text=True,
                )
                record["clients"].append(
                    {
                        "args": client_args,
                        "rc": client.returncode,
                        "seconds": round(time.monotonic() - t0, 1),
                        "out": client.stdout[-6000:],
                        "err": client.stderr[-6000:],
                    }
                )
                (out / "run.json").write_text(json.dumps(record, indent=1))
                volume.commit()
                if server.poll() is not None:
                    raise RuntimeError("vLLM exited during the clients")
        finally:
            server.terminate()
            try:
                server.wait(timeout=60)
            except subprocess.TimeoutExpired:
                server.kill()
            stop.set()
            record["total_seconds"] = round(time.monotonic() - start, 1)
            (out / "run.json").write_text(json.dumps(record, indent=1))
            volume.commit()
    return record


@app.function(image=vllm_image, gpu="H200", cpu=8, memory=131072, timeout=90 * 60, **LIMITS)
def serve_and_run(model_dir: str, label: str, run_id: str, clients: list[list[str]]):
    """One H200 at a time for sampling, screening and development checks."""
    return _serve(model_dir, label, run_id, clients)


@app.function(
    image=vllm_image,
    gpu="H200",
    cpu=8,
    memory=131072,
    timeout=60 * 60,
    **(LIMITS | {"max_containers": FINAL_CONTAINERS}),
)
def serve_final(model_dir: str, label: str, run_id: str, clients: list[list[str]]):
    """The final comparison: one H200 per endpoint and inference seed, up to six at once."""
    return _serve(model_dir, label, run_id, clients)


def _run_logged(command, log_path, env=None, cwd=None):
    t0 = time.monotonic()
    with open(log_path, "w") as log:
        rc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=cwd).returncode
    tail = Path(log_path).read_text()[-6000:]
    return {"cmd": command, "rc": rc, "seconds": round(time.monotonic() - t0, 1), "tail": tail}


HALO_ENV = {"PYTHONPATH": "/workspace:/opt/src"}


def _schedule(rows, accumulation):
    """Optimizer updates for EPOCHS passes over the rows, rounded up to SAVES evenly spaced saves."""
    every = math.ceil(EPOCHS * math.ceil(rows / accumulation) / SAVES)
    return {"max_steps": SAVES * every, "save_steps": every, "eval_steps": every}


@app.function(image=halo_image, gpu="H200", cpu=8, memory=131072, timeout=120 * 60, **LIMITS)
def train(run_id: str, config: str, rows: str):
    """Halo SFT with the collator capture, then reload the last adapter in transformers on the same GPU.

    With rows, a Volume directory holding train.jsonl and validation.jsonl, the splits are saved for Halo first and the
    schedule follows the train row count.
    """
    out = Path(MOUNT) / "runs" / run_id / "train"
    out.mkdir(parents=True, exist_ok=False)
    record = {"image": HALO_IMAGE, "host": _host(), "config": config, "rows": rows}
    stop = threading.Event()
    threading.Thread(target=_gpu_sampler, args=(out / "gpu.jsonl", stop), daemon=True).start()
    env = {**os.environ, **HALO_ENV}
    overrides = [f"--model_name_or_path={RELEASE}", f"--output_dir={out / 'ckpt'}"]
    config_path = CONFIGS / config
    try:
        if rows:
            record["splits"] = _run_logged(
                ["python", "-m", "spreadsheets.splits", rows, str(out / "dataset")],
                out / "splits.log",
                env=env,
                cwd="/opt/src",
            )
            if record["splits"]["rc"]:
                raise RuntimeError("Saving the splits failed")
            count = len((Path(rows) / "train.jsonl").read_text().splitlines())
            settings = yaml.safe_load(config_path.read_text())
            schedule = _schedule(count, settings["gradient_accumulation_steps"])
            record["schedule"] = schedule | {"train_rows": count}
            # Halo takes no CLI override for dataset, a str-or-list field, so the run gets its own copy of the config.
            config_path = out / "config.yaml"
            config_path.write_text(yaml.safe_dump(settings | schedule | {"dataset": str(out / "dataset")}))
        record["train"] = _run_logged(
            [
                "python",
                "-m",
                "spreadsheets.halo_capture",
                str(out / "capture.jsonl"),
                str(config_path),
                *overrides,
            ],
            out / "train.log",
            env=env,
            cwd="/workspace",
        )
        volume.commit()
        checkpoints = sorted((out / "ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        record["checkpoints"] = [p.name for p in checkpoints]
        if record["train"]["rc"] == 0 and checkpoints:
            state = json.loads((checkpoints[-1] / "trainer_state.json").read_text())
            record["log_history"] = state.get("log_history")
            record["adapter_check"] = _run_logged(
                [
                    "python",
                    "-m",
                    "spreadsheets.adapter_check",
                    "--base",
                    RELEASE,
                    "--adapter",
                    str(checkpoints[-1]),
                    "--tokens",
                    f"{MOUNT}/data/v3/tokens.jsonl",
                    "--out",
                    str(out / "adapter_check.json"),
                ],
                out / "adapter_check.log",
                env=env,
                cwd="/opt/src",
            )
    finally:
        stop.set()
        (out / "run.json").write_text(json.dumps(record, indent=1))
        volume.commit()
    return record


@app.function(image=halo_image, cpu=8, memory=32768, timeout=45 * 60, **LIMITS)
def merge(run_id: str, checkpoint: str):
    """Streaming merge into a fresh directory, restore the release's non-weight files, then verify bit for bit."""
    out = Path(MOUNT) / "runs" / run_id / "merge" / checkpoint
    out.mkdir(parents=True, exist_ok=False)
    adapter = Path(MOUNT) / "runs" / run_id / "train" / "ckpt" / checkpoint
    if not adapter.is_dir():
        raise FileNotFoundError(f"No adapter at {adapter}")
    merged = out / "model"
    env = {**os.environ, **HALO_ENV}
    record = {"image": HALO_IMAGE, "adapter": str(adapter)}
    record["merge"] = _run_logged(
        [
            "python",
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(adapter),
            "--output_dir",
            str(merged),
            "--streaming",
        ],
        out / "merge.log",
        env=env,
        cwd="/workspace",
    )
    if record["merge"]["rc"] == 0:
        restored = {}
        for path in sorted(Path(RELEASE).iterdir()):
            if (
                path.is_file()
                and (path.name == "mtp.safetensors" or not path.name.endswith(".safetensors"))
                and path.name != "model.safetensors.index.json"
            ):
                target = merged / path.name
                if not target.exists():
                    restored[path.name] = "missing"
                elif not filecmp.cmp(path, target, shallow=False):
                    restored[path.name] = "differed"
                    shutil.copy(target, out / f"merge-wrote-{path.name}")
                else:
                    continue
                shutil.copy(path, target)
        for path in sorted(Path(RELEASE).rglob("*")):
            relative = path.relative_to(RELEASE)
            if relative.parts[0] == ".cache":
                continue
            if path.is_file() and len(relative.parts) > 1 and not (merged / relative).exists():
                (merged / relative).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path, merged / relative)
                restored[str(relative)] = "missing"
        record["restored_from_release"] = restored
        record["check"] = _run_logged(
            [
                "python",
                "-m",
                "spreadsheets.merge_check",
                "--base",
                RELEASE,
                "--merged",
                str(merged),
                "--adapter",
                str(adapter),
                "--out",
                str(out / "merge_check.json"),
            ],
            out / "merge_check.log",
            env=env,
            cwd="/opt/src",
        )
    (out / "run.json").write_text(json.dumps(record, indent=1))
    volume.commit()
    return record


@app.function(image=halo_image, gpu="H200", cpu=8, memory=131072, timeout=150 * 60, **LIMITS)
def rehearse_train(run_id: str, rows: str):
    """The judges' training command from the Halo checkout root, with the rows from the Volume."""
    out = Path(MOUNT) / "runs" / run_id / "train"
    argv = ["python", "-m", "spreadsheets.train", "--rows", rows, "--out", str(out)]
    record = _run_logged(argv, f"/tmp/{run_id}-train.log", env={**os.environ, **HALO_ENV}, cwd="/workspace")
    volume.commit()
    return record


@app.function(
    image=judge_vllm_image,
    gpu="H200",
    cpu=8,
    memory=131072,
    timeout=90 * 60,
    **(LIMITS | {"max_containers": REHEARSAL_CONTAINERS}),
)
def rehearse_eval(run_id: str, label: str, model: str, seed: int, generation_seed: int):
    """The judges' eval command on one GPU, with its own client install in the container's /tmp."""
    out = Path(MOUNT) / "runs" / run_id / label
    argv = ["python3", "-m", "spreadsheets.evaluate", "--model", model, "--seed", str(seed)]
    argv += ["--generation-seed", str(generation_seed), "--out", str(out)]
    record = _run_logged(argv, f"/tmp/{run_id}-{label}.log", cwd="/opt/src")
    volume.commit()
    return record


@app.function(
    image=vllm_image, cpu=4, memory=16384, timeout=90 * 60, secrets=[modal.Secret.from_name("huggingface")], **LIMITS
)
def publish_model():
    """Upload the frozen merged model and its adapter to the release repo, keeping the repo's own model card."""
    api = HfApi()
    if api.whoami()["name"] != RELEASE_REPO.split("/")[0]:
        raise RuntimeError("The huggingface secret belongs to another account")
    skip = ["README.md", ".gitattributes", ".cache/**"]
    model = FINAL_ENDPOINTS["ckpt-354"]
    api.upload_folder(repo_id=RELEASE_REPO, folder_path=model, ignore_patterns=skip, commit_message="Merged weights")
    adapter = ["adapter_model.safetensors", "adapter_config.json"]
    api.upload_folder(
        repo_id=RELEASE_REPO,
        folder_path=RELEASE_ADAPTER,
        path_in_repo="adapter",
        allow_patterns=adapter,
        commit_message="LoRA adapter",
    )
    remote = {f.rfilename: f for f in api.model_info(RELEASE_REPO, files_metadata=True).siblings}
    local = {**{p.name: p for p in Path(model).iterdir() if p.is_file()}}
    local |= {f"adapter/{name}": Path(RELEASE_ADAPTER) / name for name in adapter}
    checks = {}
    for name, path in sorted(local.items()):
        if name in skip:
            continue
        entry = remote.get(name)
        lfs = entry and entry.lfs
        expected = _sh(f"sha256sum {shlex.quote(str(path))}")["out"].split()[0] if lfs else None
        checks[name] = {
            "size_ok": bool(entry) and entry.size == path.stat().st_size,
            "sha256_ok": None if not lfs else lfs.sha256 == expected,
        }
    return {"repo": RELEASE_REPO, "sha": api.model_info(RELEASE_REPO).sha, "checks": checks}


def _probe_client():
    return ["spreadsheets.serve_probe", "--tokenizer", RELEASE, "--artifacts", f"{MOUNT}/data/v3"]


def _episodes_client(split, seed, first=0, count=12, record=False, concurrency=12):
    args = ["spreadsheets.episodes", "--tokenizer", RELEASE, "--split", split, "--seed", str(seed)]
    args += ["--first", str(first), "--count", str(count), "--concurrency", str(concurrency)]
    return args + (["--record"] if record else [])


def _timing_client(seed):
    return _episodes_client("timing", seed)


def _general_client():
    return ["spreadsheets.episodes", "--tokenizer", RELEASE, "--count", "0", "--general"]


def _workbook_clients(first, count, concurrency):
    """Development workbooks first..first+count at every protocol seed."""
    seeds = json.loads((ROOT / "protocol.json").read_text())["workbook"]["seeds"]
    return [_episodes_client("dev", seed, first=first, count=count, concurrency=concurrency) for seed in seeds]


def _development_clients():
    """The Halo development slot at every protocol seed, then the 64 development general prompts."""
    return [*_workbook_clients(12, 12, 12), _general_client()]


def _final_clients(seed, protocol):
    """Every final workbook at one inference seed. The first protocol seed's container also scores the sealed suite."""
    final = ["--generation-seed", str(protocol["generation_seeds"]["final"])]
    clients = [_episodes_client("final", seed, count=FINAL_PROJECTS, concurrency=24) + final]
    if seed == protocol["workbook"]["seeds"][0]:
        clients.append(["spreadsheets.sealed", "--data", SEALED, "--tokenizer", RELEASE])
    return clients


def _sampling_clients():
    """Candidates on every training state and the Tinker development slot, recorded for row selection."""
    return [
        _episodes_client(split, seed, count=count, record=True, concurrency=24)
        for seed in CANDIDATE_SEEDS
        for split, count in (("train", 48), ("dev", 12))
    ]


@app.local_entrypoint()
def main(
    job: str,
    run_id: str = "",
    checkpoint: str = "",
    model_dir: str = "",
    label: str = "",
    seeds: str = "307",
    config: str = "",
    rows: str = "",
    first: int = 24,
    count: int = 48,
    generation: int = 0,
):
    if job == "probe":
        for name, fn in (("vllm", probe_vllm_image), ("halo", probe_halo_image)):
            sys.stdout.write(f"== {name}\n")
            for check in fn.remote():
                sys.stdout.write(json.dumps(check, indent=1) + "\n")
        return
    if job == "grader":
        for check in grader_tests.remote():
            sys.stdout.write(json.dumps(check, indent=1) + "\n")
        return
    if job == "download":
        sys.stdout.write(json.dumps(download_release.remote(), indent=1) + "\n")
        return
    if job == "sealed":
        for check in prepare_sealed.remote():
            sys.stdout.write(json.dumps(check, indent=1) + "\n")
        return
    if not run_id:
        raise SystemExit("--run-id is required")
    if job == "serve":
        clients = [_probe_client(), *[_timing_client(int(s)) for s in seeds.split(",")], _general_client()]
        result = serve_and_run.remote(model_dir or RELEASE, label or "stock", run_id, clients)
    elif job == "sample":
        result = serve_and_run.remote(RELEASE, label or "stock", run_id, _sampling_clients() + _development_clients())
    elif job == "collect":
        if not model_dir or not label:
            raise SystemExit("Collect requires --model-dir and --label")
        candidates = [int(s) for s in seeds.split(",")]
        protocol = json.loads((ROOT / "protocol.json").read_text())
        reserved = {*CANDIDATE_SEEDS, *protocol["workbook"]["seeds"], protocol["general"]["seed"]}
        if len(set(candidates)) != len(candidates) or reserved.intersection(candidates):
            raise SystemExit("Choose distinct candidate seeds outside the stock and evaluation sets")
        if first < 0 or count < 1:
            raise SystemExit("Choose a nonnegative first index and a positive count")
        clients = [_episodes_client("train", s, first, count, record=True, concurrency=24) for s in candidates]
        result = serve_and_run.remote(model_dir, label, run_id, clients)
    elif job in ("eval", "screen"):
        if not model_dir:
            raise SystemExit("--model-dir is required")
        timing = [_timing_client(int(s)) for s in seeds.split(",")]
        clients = _development_clients()
        if job == "screen":
            clients.extend(_workbook_clients(24, 48, 24))
        result = serve_and_run.remote(model_dir, label or "merged", run_id, clients + timing)
    elif job == "confirm":
        if not label:
            raise SystemExit("--label is required")
        result = serve_and_run.remote(model_dir or RELEASE, label, run_id, _workbook_clients(first, count, 24))
    elif job == "final":
        if model_dir or label:
            raise SystemExit("The final endpoints are fixed; pass only --seeds")
        protocol = json.loads((ROOT / "protocol.json").read_text())
        chosen = [int(s) for s in seeds.split(",")]
        if len(set(chosen)) != len(chosen) or not set(chosen) <= set(protocol["workbook"]["seeds"]):
            raise SystemExit("Choose distinct protocol inference seeds")
        calls = [
            serve_final.spawn(path, f"{name}-{seed}", run_id, _final_clients(seed, protocol))
            for seed in chosen
            for name, path in FINAL_ENDPOINTS.items()
        ]
        result = [call.get() for call in calls]
    elif job == "publish":
        result = publish_model.remote()
    elif job == "rehearse-train":
        if not rows:
            raise SystemExit("--rows is required")
        result = rehearse_train.remote(run_id, rows)
    elif job == "rehearse-eval":
        protocol = json.loads((ROOT / "protocol.json").read_text())
        if generation <= 0 or generation in protocol["generation_seeds"].values():
            raise SystemExit("Rehearse on a fresh generation seed")
        endpoints = (
            {"retrained": model_dir} if model_dir else {"stock": MODEL, "released": FINAL_ENDPOINTS["ckpt-354"]}
        )
        calls = [
            rehearse_eval.spawn(run_id, f"{name}-{generation}-{seed}", path, int(seed), generation)
            for seed in seeds.split(",")
            for name, path in endpoints.items()
        ]
        result = [call.get() for call in calls]
    elif job == "train":
        result = train.remote(run_id, config or "mini-tiny-lora.yaml", rows)
    elif job == "merge":
        result = merge.remote(run_id, checkpoint)
    else:
        raise SystemExit(f"unknown job {job}")
    sys.stdout.write(json.dumps(result, indent=1, default=str)[-20000:] + "\n")
