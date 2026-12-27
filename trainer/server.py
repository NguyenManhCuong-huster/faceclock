"""
Find My Friend - training service.

Runs the DVC pipeline (dvc repro) on request, one job at a time, pushes the
data version it trained on to the DVC remote (dvc push), then asks the live
model API to load the new @champion versions. The web app's "Train"
button talks to this service.

    GET  /params    training settings from params.yaml (epochs, early stopping, ...)
    PUT  /params    change them (not while training)
    POST /train     start dvc repro            (409 if a job is already running)
                    body {"models": [...]} trains only those models (default: all)
    POST /cancel    stop the running job
    GET  /status    state, current stage, log tail, result
    GET  /metrics   Prometheus metrics (training state, progress, results)

The project folder is mounted at /project, so training uses the same raw/,
params.yaml, dvc.lock and DVC cache as training on the laptop. MLflow and the
model API are reached through the proxy, so a blue-green switch never breaks a
running job.
"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

import httpx
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, Field, field_validator

PROJECT = Path(os.environ.get("PROJECT_DIR", "/project"))
API_URL = os.environ.get("API_URL", "http://fmf-proxy:8000").rstrip("/")
LOG_PATH = PROJECT / "logs" / "train.log"
STAGE_RE = re.compile(r"Running stage '([^']+)'")
SKIP_RE = re.compile(r"Stage '([^']+)' didn't change, skipping")
EPOCH_RE = re.compile(r"\[(\w+)\] epoch\s+(\d+)")

app = FastAPI(title="Find My Friend - trainer")
lock = threading.Lock()
job: dict = {"state": "idle"}           # idle | running | succeeded | failed | cancelled
proc: subprocess.Popen | None = None
worker: threading.Thread | None = None  # the thread running the current job
tail: deque[str] = deque(maxlen=60)

# ---------------------------------------------------------------- Prometheus metrics
JOBS = Counter("fmf_training_jobs_total", "finished training jobs", ["result"])   # succeeded|failed|cancelled
JOBS_STARTED = Counter("fmf_training_jobs_started_total", "training jobs started")
RUNNING = Gauge("fmf_training_running", "1 while a training job runs")
PROGRESS = Gauge("fmf_training_progress_ratio", "progress of the running job, 0..1")
ELAPSED = Gauge("fmf_training_elapsed_seconds", "run time of the current or last job")
ETA = Gauge("fmf_training_eta_seconds", "estimated time left of the running job (0 if unknown)")
LAST_FINISHED = Gauge("fmf_training_last_finished_timestamp_seconds", "unix time the last job ended")
LAST_SUCCESS = Gauge("fmf_training_last_success_timestamp_seconds", "unix time the last job succeeded")
STAGE = Gauge("fmf_training_stage_info", "1 for the stage being run", ["stage"])
for _r in ("succeeded", "failed", "cancelled"):
    JOBS.labels(_r)
DATA_PUSHES = Counter("fmf_data_pushes_total", "dvc push after training", ["result"])   # ok|failed
DATA_FILES = Gauge("fmf_data_raw_files", "photos in the raw/ version recorded in raw.dvc")
DATA_INFO = Gauge("fmf_data_version_info", "1 for the raw/ version (md5) recorded in raw.dvc", ["md5"])
for _r in ("ok", "failed"):
    DATA_PUSHES.labels(_r)


def total_stages() -> list[str]:
    """Stage names in run order, e.g. prepare, tune@resnet18, ... (for the progress bar)."""
    try:
        out = subprocess.run(["dvc", "stage", "list", "--name-only"], cwd=PROJECT,
                             capture_output=True, text=True, timeout=60)
        return [s.strip() for s in out.stdout.splitlines() if s.strip()]
    except Exception:
        return []


def reload_api() -> dict:
    r = httpx.post(f"{API_URL}/reload", timeout=300, trust_env=False)
    r.raise_for_status()
    return r.json()


def data_version() -> dict:
    """The raw/ version DVC recorded in raw.dvc (dvc repro updates it when photos change)."""
    try:
        out = yaml.safe_load((PROJECT / "raw.dvc").read_text())["outs"][0]
        return {"md5": out["md5"].removesuffix(".dir"), "nfiles": out.get("nfiles"), "size": out.get("size")}
    except Exception:
        return {}


def refresh_data_gauges() -> None:
    v = data_version()
    DATA_INFO.clear()
    if v:
        DATA_INFO.labels(v["md5"]).set(1)
        DATA_FILES.set(v.get("nfiles") or 0)


def push_data(job: dict) -> None:
    """dvc push: copy this data version (raw/, face crops) to the DVC remote so it
    can be restored later with git checkout + dvc pull. A failed push does not
    fail the job - the models are already trained and registered."""
    job["data_version"] = data_version()
    try:
        out = subprocess.run(["dvc", "push"], cwd=PROJECT, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=600)
        last = (out.stdout.strip().splitlines() or [""])[-1]
        if out.returncode == 0:
            job["data_push"] = last or "ok"
            DATA_PUSHES.labels("ok").inc()
        else:
            job["data_push"] = f"failed: {(out.stderr or out.stdout).strip()[-300:]}"
            DATA_PUSHES.labels("failed").inc()
    except Exception as e:
        job["data_push"] = f"failed: {e}"
        DATA_PUSHES.labels("failed").inc()


MODELS = ("custom_cnn", "mobilenet_v3_small", "resnet18")


def repro_targets(models: list[str]) -> list[str]:
    """dvc repro targets. One final@<model> pulls in prepare and tune@<model>;
    compare needs all three models, so it only runs when all are selected."""
    if set(models) == set(MODELS):
        return []                                   # whole pipeline
    return [f"final@{m}" for m in models]


def run_job(job: dict, tail: deque):
    """Run one job. Writes only to its own job dict and tail."""
    global proc
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists():                       # keep the previous job's log for debugging
        LOG_PATH.replace(LOG_PATH.with_name("train.prev.log"))
    with open(LOG_PATH, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            ["dvc", "repro", *repro_targets(job["models"])], cwd=PROJECT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1, start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"},
        )
        for raw in proc.stdout:
            # tqdm redraws with \r - keep only the last state of each line
            line = raw.rstrip("\n").split("\r")[-1].rstrip()
            if not line:
                continue
            log.write(line + "\n")
            log.flush()
            tail.append(line)
            if m := STAGE_RE.search(line):
                job["done_stages"] += [job["stage"]] if job.get("stage") in job["plan"] else []
                job.update(stage=m.group(1), run=0, epoch=0)
            elif m := SKIP_RE.search(line):
                job["done_stages"].append(m.group(1))
                job.setdefault("skipped", []).append(m.group(1))
            elif m := EPOCH_RE.search(line):
                ep = int(m.group(2))
                if ep == 1 or ep <= job.get("epoch", 0):     # a new trial / seed starts at epoch 1
                    job["run"] = job.get("run", 0) + 1
                job["epoch"] = ep
        code = proc.wait()

    job["finished"] = time.time()
    if job.get("stage") in job["plan"] and code == 0:
        job["done_stages"].append(job["stage"])
    if job["state"] == "cancelled":
        job["killed_runs"] = close_open_runs(job["started"])
        return
    if code == 0 or any(s.startswith("final@") for s in job["done_stages"]):
        push_data(job)                          # back up the data version these models used
    if code != 0:
        job.update(state="failed", error=f"dvc repro exited with code {code}")
        # a final@<model> that finished has already registered a new @champion:
        # serve it even if a later stage (e.g. compare) failed
        if any(s.startswith("final@") for s in job["done_stages"]):
            try:
                job["reloaded"] = reload_api()
                job["error"] += " - the models that finished training are live"
            except Exception as e:
                job["error"] += f"; reloading the API failed too: {e}"
        return
    try:
        job["reloaded"] = reload_api()
        job["state"] = "succeeded"
    except Exception as e:
        job.update(state="failed", error=f"trained, but reloading the API failed: {e}")


# ---------------------------------------------------------------- params
# The settings the web page may change: (section, key) in params.yaml.
EDITABLE = {
    "tune_enabled": ("tune", "enabled"),
    "tune_trials": ("tune", "n_trials"),
    "tune_epochs": ("tune", "epochs"),
    "tune_patience": ("tune", "patience"),
    "tune_warmup": ("tune", "pruner_warmup_epochs"),
    "final_epochs": ("final", "epochs"),
    "final_patience": ("final", "patience"),
    "final_seeds": ("final", "seeds"),
}
PARAMS = PROJECT / "params.yaml"


class TrainParams(BaseModel):
    tune_enabled: bool = True                    # false: skip the Optuna search
    tune_trials: int = Field(ge=1, le=200)       # Optuna trials per model
    tune_epochs: int = Field(ge=1, le=300)       # max epochs per trial
    tune_patience: int = Field(ge=1, le=300)     # early stopping per trial
    tune_warmup: int = Field(ge=0, le=300)       # never prune a trial before this epoch
    final_epochs: int = Field(ge=1, le=300)      # max epochs of the final training
    final_patience: int = Field(ge=1, le=300)    # early stopping of the final training
    final_seeds: list[int] = Field(min_length=1, max_length=10)

    @field_validator("final_seeds")
    @classmethod
    def distinct(cls, v):
        if len(set(v)) != len(v) or any(s < 0 for s in v):
            raise ValueError("seeds must be different, non-negative numbers")
        return v


def read_params() -> dict:
    p = yaml.safe_load(PARAMS.read_text(encoding="utf-8"))
    out = {k: p[sec].get(key) for k, (sec, key) in EDITABLE.items()}
    out["tune_enabled"] = out["tune_enabled"] is not False        # missing key -> search on
    return out


def write_params(values: dict):
    """Change only the values, keeping comments and layout (params.yaml is read by people too)."""
    wanted = {(sec, key): val for k, (sec, key) in EDITABLE.items() if (val := values.get(k)) is not None}
    with open(PARAMS, encoding="utf-8", newline="") as f:     # newline="": keep CRLF / LF as it is
        lines, section, done = f.read().splitlines(keepends=True), None, set()
    for i, line in enumerate(lines):
        if m := re.match(r"^([A-Za-z_]\w*):", line):
            section = m.group(1)
            continue
        m = re.match(r"^(  )([A-Za-z_]\w*)(:[ \t]*)([^#\n]*?)([ \t]*(#.*)?)(\r?\n?)$", line)
        if m and (section, m.group(2)) in wanted:
            val = wanted[(section, m.group(2))]
            text = ("true" if val else "false") if isinstance(val, bool) \
                else "[" + ", ".join(map(str, val)) + "]" if isinstance(val, list) else str(val)
            lines[i] = f"{m.group(1)}{m.group(2)}{m.group(3)}{text}{m.group(5)}{m.group(7)}"
            done.add((section, m.group(2)))
    missing = set(wanted) - done
    if missing:
        raise HTTPException(500, f"params.yaml has no {sorted(missing)}")
    with open(PARAMS, "w", encoding="utf-8", newline="") as f:
        f.write("".join(lines))


@app.get("/params")
def get_params():
    return read_params()


@app.put("/params")
def put_params(body: TrainParams):
    if busy():
        raise HTTPException(409, "Training is running - change the settings after it finishes")
    write_params(body.model_dump())
    return read_params()


# ---------------------------------------------------------------- progress
def make_plan(params: dict, models: list[str]) -> dict:
    """Work of every stage in "epochs" (at most), from the settings in params.yaml."""
    plan = {}
    for st in total_stages():
        model = st.split("@")[1] if "@" in st else None
        if (model and model not in models) or (st == "compare" and set(models) != set(MODELS)):
            continue
        kind = st.split("@")[0]
        if kind == "tune" and not params.get("tune_enabled", True):
            plan[st] = {"runs": 1, "epochs": 1}       # just writes the fixed values: seconds
        elif kind == "tune":
            plan[st] = {"runs": params["tune_trials"], "epochs": params["tune_epochs"]}
        elif kind == "final":
            plan[st] = {"runs": len(params["final_seeds"]), "epochs": params["final_epochs"]}
        else:
            plan[st] = {"runs": 1, "epochs": 1}       # prepare / compare: short
    return plan


def progress() -> dict:
    plan = job.get("plan") or {}
    units = lambda st: plan[st]["runs"] * plan[st]["epochs"]
    total = sum(units(st) for st in plan) or 1
    done = sum(units(st) for st in set(job.get("done_stages", [])) if st in plan)
    st = job.get("stage")
    cur = {}
    if job.get("state") == "running" and st in plan:
        p, run, ep = plan[st], job.get("run", 0), job.get("epoch", 0)
        # finished runs count in full (early stopping ends them before the max epochs)
        done += min(units(st), max(0, run - 1) * p["epochs"] + min(ep, p["epochs"]))
        cur = {"stage": st, "run": run, "runs": p["runs"], "epoch": ep, "epochs": p["epochs"],
               "kind": "trial" if st.startswith("tune") else "seed" if st.startswith("final") else ""}
    if job.get("state") == "succeeded":
        done = total
    pct = round(100 * done / total, 1)
    out = {"percent": pct, "stage_index": len(set(job.get("done_stages", []))) + (1 if cur else 0),
           "stage_count": len(plan), "current": cur}
    elapsed = time.time() - job["started"] if "started" in job else 0
    if job.get("state") == "running" and 2 <= pct < 100 and elapsed > 30:
        out["eta_s"] = round(elapsed * (100 - pct) / pct)     # upper-ish estimate
    return out


def run_job_tracked(job: dict, tail: deque):
    """run_job, then count its final state (succeeded / failed / cancelled) for Prometheus."""
    try:
        run_job(job, tail)
    except Exception as e:
        job.update(state="failed", error=f"trainer error: {e}", finished=time.time())
        raise
    finally:
        result = job.get("state")
        JOBS.labels(result if result in ("succeeded", "failed", "cancelled") else "failed").inc()
        LAST_FINISHED.set(job.get("finished") or time.time())
        if result == "succeeded":
            LAST_SUCCESS.set(job["finished"])


def close_open_runs(started: float) -> int:
    """Mark the MLflow runs the cancelled job left open as KILLED."""
    try:
        import mlflow
        client = mlflow.MlflowClient(os.environ.get("MLFLOW_TRACKING_URI"))
        exp = client.get_experiment_by_name(yaml.safe_load(PARAMS.read_text())["mlflow"]["experiment"])
        if exp is None:
            return 0
        runs = client.search_runs([exp.experiment_id], "attributes.status = 'RUNNING'", max_results=200)
        started_ms = started * 1000
        n = 0
        for r in runs:
            if r.info.start_time >= started_ms - 60_000:
                client.set_terminated(r.info.run_id, "KILLED")
                n += 1
        return n
    except Exception:
        return -1


def busy() -> bool:
    """A job is running, or a cancelled one has not finished cleaning up yet."""
    return job.get("state") == "running" or (worker is not None and worker.is_alive())


# ---------------------------------------------------------------- endpoints
class TrainRequest(BaseModel):
    models: list[str] = Field(default_factory=lambda: list(MODELS), min_length=1)

    @field_validator("models")
    @classmethod
    def known(cls, v):
        bad = [m for m in v if m not in MODELS]
        if bad:
            raise ValueError(f"unknown model(s) {bad}; choose from {list(MODELS)}")
        return [m for m in MODELS if m in v]          # pipeline order, no duplicates


@app.post("/train")
def train(body: TrainRequest | None = None):
    global job, tail, worker
    models = (body or TrainRequest()).models
    with lock:
        if busy():
            raise HTTPException(409, "Training is already running (or still stopping)")
        params = read_params()
        new = {"state": "running", "started": time.time(), "stage": "starting", "done_stages": [],
               "params": params, "models": models, "plan": make_plan(params, models)}
        job, tail = new, deque(maxlen=60)          # fresh objects: the old job keeps its own
        worker = threading.Thread(target=run_job_tracked, args=(job, tail), daemon=True)
        worker.start()
        JOBS_STARTED.inc()
    return status()


def stop_process(p: subprocess.Popen):
    """SIGTERM to dvc and the stage it runs; SIGKILL if they are still alive after 15 s."""
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        p.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@app.post("/cancel")
def cancel():
    if job.get("state") != "running" or proc is None:
        raise HTTPException(409, "No training is running")
    job["state"] = "cancelled"
    threading.Thread(target=stop_process, args=(proc,), daemon=True).start()
    return status()


@app.get("/status")
def status():
    out = {k: v for k, v in job.items() if k not in ("plan",)}
    now = job.get("finished") or time.time()
    if "started" in job:
        out["elapsed_s"] = round(now - job["started"])
        out["progress"] = progress()
        out["stopping"] = job.get("state") == "cancelled" and worker is not None and worker.is_alive()
    out["log_tail"] = list(tail)[-25:]
    return out


@app.get("/metrics", include_in_schema=False)
def metrics():
    running = job.get("state") == "running"
    RUNNING.set(1 if busy() else 0)
    STAGE.clear()
    if "started" in job:
        pr = progress()
        PROGRESS.set(pr["percent"] / 100)
        ETA.set(pr.get("eta_s", 0) if running else 0)
        ELAPSED.set((job.get("finished") or time.time()) - job["started"])
        if running and job.get("stage"):
            STAGE.labels(job["stage"]).set(1)
    refresh_data_gauges()
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health():
    return {"status": "ok", "state": "running" if busy() else job.get("state", "idle")}
