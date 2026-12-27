"""
Find My Friend - real-time web app.

Serves the webcam page and forwards each frame to the model API, so the
browser only talks to this server (no CORS issues, works the same in Docker).

    uvicorn app.server:app --port 8501        then open http://127.0.0.1:8501

API_URL (env) points at the model API - http://127.0.0.1:8000 locally,
http://api:8000 inside Docker Compose.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel

from app import db

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
TRAINER_URL = os.environ.get("TRAINER_URL", "http://127.0.0.1:8600").rstrip("/")
STATIC = Path(__file__).parent / "static"
# Training photos, one folder per person (the DVC-tracked raw/ folder).
RAW_DIR = Path(os.environ.get("RAW_DIR", Path(__file__).resolve().parents[1] / "raw"))
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}   # same as src/data/make_dataset.py
# employee id = folder name = model class. Older folders may be lower case.
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
PROTECTED = {"unknown"}   # the pipeline needs the strangers class (and splits it by person)
MIN_NEW_PHOTOS = 10       # enough for the train / val / test block split of a new person
MAX_PHOTO_BYTES = 15 * 1024 * 1024
MAX_UPLOAD_FILES = 200

app = FastAPI(title="Find My Friend - app", docs_url=None, redoc_url=None)
# trust_env=False: calls between our own services must never go through a system proxy
client = httpx.AsyncClient(base_url=API_URL, timeout=20, trust_env=False)


# ---------------------------------------------------------------- Prometheus metrics
HTTP_REQUESTS = Counter("fmf_http_requests_total", "HTTP requests", ["handler", "method", "code"])
HTTP_LATENCY = Histogram("fmf_http_request_duration_seconds", "HTTP request time (API call included)",
                         ["handler"], buckets=(.01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10))
CHECKINS = Counter("fmf_checkin_decisions_total",
                   "check-in decisions: recorded | cooldown | unknown | below_threshold | no_face | ...",
                   ["status"])
CHECKINS_RECORDED = Counter("fmf_checkins_recorded_total", "check-ins written to the database", ["emp_id"])
CHECKIN_CONFIDENCE = Histogram("fmf_checkin_confidence", "confidence of the recorded check-ins",
                               buckets=(.4, .5, .6, .65, .7, .75, .8, .85, .9, .95, 1))
API_ERRORS = Counter("fmf_api_unreachable_total", "calls to the model API that failed to connect")
EMPLOYEES = Gauge("fmf_employees", "employees in the database")
PHOTOS = Gauge("fmf_training_photos", "training photos in raw/ per folder", ["emp_id"])
# series at 0 from the start, so rate() also counts the first scans after a deploy
for _s in ("recorded", "cooldown", "unknown", "below_threshold", "no_face"):
    CHECKINS.labels(_s)
HTTP_LATENCY.labels("/api/predict")
HTTP_REQUESTS.labels("/api/predict", "POST", "200")


@app.middleware("http")
async def http_metrics(request: Request, call_next):
    t = time.perf_counter()
    code = 500
    try:
        response = await call_next(request)
        code = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        handler = getattr(route, "path", None) or "other"     # the route template, never the raw URL
        if handler != "/metrics":
            HTTP_REQUESTS.labels(handler, request.method, str(code)).inc()
            HTTP_LATENCY.labels(handler).observe(time.perf_counter() - t)


@app.get("/metrics", include_in_schema=False)
def metrics():
    try:
        EMPLOYEES.set(len(db.employees()))
    except Exception:
        pass
    PHOTOS.clear()
    for f in folders():
        PHOTOS.labels(f).set(len(photos(RAW_DIR / f)))
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def forward(method: str, path: str, **kwargs) -> JSONResponse:
    try:
        r = await client.request(method, path, **kwargs)
    except httpx.HTTPError as e:
        API_ERRORS.inc()
        raise HTTPException(502, f"Model API not reachable at {API_URL}: {e}") from None
    return JSONResponse(r.json(), status_code=r.status_code)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
async def health():
    return await forward("GET", "/health")


@app.get("/api/stats")
async def stats():
    return await forward("GET", "/stats")


CHECKIN_MODEL = os.environ.get("CHECKIN_MODEL", "sface_match")
CHECKIN_THRESHOLD = float(os.environ.get("CHECKIN_THRESHOLD", 0.6))


def as_float(v, default: float) -> float:
    try:
        return min(1.0, max(0.0, float(v)))
    except (TypeError, ValueError):
        return default


@app.post("/api/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    """
    ?model=all -> /predict_all, otherwise /predict?model=<name>; threshold and
    match_threshold are passed through. Every label (an employee id) gets the
    employee's name. With ?checkin=1 a check-in is written when the check-in
    model recognises an employee with confidence >= checkin_threshold, at most
    once per CHECKIN_COOLDOWN_S seconds per person.
    The frame is only held in memory and is never written to disk: photos are
    stored only when they are added as training photos (/api/people/.../photos).
    """
    params = dict(request.query_params)
    model = params.pop("model", "all")
    do_checkin = params.pop("checkin", "0") in ("1", "true")
    checkin_model = params.pop("checkin_model", CHECKIN_MODEL)
    checkin_threshold = as_float(params.pop("checkin_threshold", None), CHECKIN_THRESHOLD)
    files = {"file": (file.filename or "frame.jpg", await file.read(), file.content_type or "image/jpeg")}
    try:
        if model == "all":
            r = await client.post("/predict_all", files=files, params=params)
        else:
            r = await client.post("/predict", files=files, params={**params, "model": model})
    except httpx.HTTPError as e:
        API_ERRORS.inc()
        raise HTTPException(502, f"Model API not reachable at {API_URL}: {e}") from None
    out = r.json()
    if r.status_code != 200:
        return JSONResponse(out, status_code=r.status_code)

    results = out.get("results") or ([out["result"]] if out.get("result") else [])
    names = {e: v["name"] for e, v in db.employees().items()}
    for res in results:
        res["name"] = names.get(res["label"])
        res["probability_names"] = {c: names.get(c) for c in res.get("probabilities", {})}

    if do_checkin:
        out["checkin"] = decide_checkin(out.get("face_found"), results, checkin_model, checkin_threshold)
        ck = out["checkin"]
        CHECKINS.labels(ck.get("status", "other")).inc()
        if ck.get("status") == "recorded":
            CHECKINS_RECORDED.labels(ck["emp_id"]).inc()
            CHECKIN_CONFIDENCE.observe(ck["confidence"])
    return out


def decide_checkin(face_found: bool, results: list[dict], model: str, threshold: float) -> dict:
    base = {"model": model, "threshold": threshold}
    if not face_found:
        return {**base, "status": "no_face"}
    res = next((r for r in results if r["model"] == model), None)
    if res is None:
        return {**base, "status": "model_not_in_request"}
    if res["label"] == "unknown":
        return {**base, "status": "unknown", "confidence": res["confidence"]}
    if res["confidence"] < threshold:
        return {**base, "status": "below_threshold", "emp_id": res["label"], "name": res.get("name"),
                "confidence": res["confidence"]}
    return {**base, **db.check_in(res["label"], model, res.get("version"), res["confidence"]),
            "threshold": threshold}


# ---------------------------------------------------------------- attendance
@app.get("/api/attendance")
def attendance(day: str | None = None, tz_offset: int = 0, emp_id: str | None = None,
               limit: int = Query(500, ge=1, le=10000)):
    """Check-ins, newest first. day=YYYY-MM-DD is a local day (tz_offset = JS getTimezoneOffset())."""
    since = until = None
    if day:
        try:
            since, until = db.utc_day_bounds(day, tz_offset)
        except ValueError:
            raise HTTPException(400, "day must be YYYY-MM-DD") from None
    return {"cooldown_s": db.COOLDOWN_S, "rows": db.attendance(since, until, emp_id, limit)}


# ---------------------------------------------------------------- people
# A person is an employee: id + name in the database, photos in raw/<emp_id>/.
# The models predict employee ids. Trained models learn a change only after
# retraining; the matching model (sface_match) after a gallery refresh, which
# this app triggers right away.

def emp_dir(emp_id: str) -> Path:
    if not ID_RE.match(emp_id):
        raise HTTPException(400, "Invalid employee id")
    d = RAW_DIR / emp_id
    if not d.is_dir():
        raise HTTPException(404, f"No employee '{emp_id}'")
    return d


def photos(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in PHOTO_EXTS)


def folders() -> list[str]:
    return sorted(d.name for d in RAW_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")) \
        if RAW_DIR.is_dir() else []


def sync_employees() -> dict[str, dict]:
    """Folders made outside the app (by hand, older versions) become employees named after the folder."""
    emps = db.employees()
    for f in folders():
        if f not in emps and f not in PROTECTED:
            try:
                db.add_employee(f, f.replace("_", " ").title())
            except Exception:
                pass
    return db.employees()


async def model_info() -> dict[str, dict]:
    try:
        r = await client.get("/models")
        return {m["model"]: m for m in r.json()} if r.status_code == 200 else {}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {}


async def refresh_gallery() -> dict | None:
    """Tell the matching model that raw/ changed (no training needed)."""
    try:
        r = await client.post("/gallery/refresh", timeout=120)
        return r.json() if r.status_code == 200 else None
    except httpx.HTTPError:
        return None


@app.get("/api/people")
async def people():
    if not RAW_DIR.is_dir():
        return {"raw_dir_found": False, "people": [], "model_classes": [], "in_sync": False}
    emps = sync_employees()
    info = await model_info()
    served = {m: v["classes"] for m, v in info.items()}
    trained = {m for m, v in info.items() if v.get("trained", True)}
    known = sorted(set().union(*served.values())) if served else []
    fs = folders()
    rows = [{"emp_id": f, "name": emps.get(f, {}).get("name", f), "photos": len(photos(RAW_DIR / f)),
             "in_model": bool(served) and all(f in cls for cls in served.values()),
             "in_models": sorted(m for m, cls in served.items() if f in cls),
             "protected": f in PROTECTED} for f in fs]
    stale = sorted(m for m, cls in served.items()
                   if set(c for c in cls if c != "unknown") != set(f for f in fs if f != "unknown"))
    return {"raw_dir_found": True, "people": rows, "model_classes": known,
            "names": {e: v["name"] for e, v in emps.items()},
            "classes_by_model": served, "trained_models": sorted(trained),
            "models_out_of_date": stale,
            "removed_not_retrained": [c for c in known if c not in fs],
            "in_sync": bool(served) and not stale}


def sniff_ext(head: bytes) -> str | None:
    """Image type from the first bytes, so only real photos are saved."""
    if head[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    if head[:2] == b"BM":
        return ".bmp"
    return None


def clean_name(name: str | None) -> str:
    name = " ".join((name or "").split())
    if not 1 <= len(name) <= 100:
        raise HTTPException(400, "Name: 1 to 100 characters")
    return name


def clean_id(emp_id: str) -> str:
    emp_id = emp_id.strip().upper()
    if not ID_RE.match(emp_id):
        raise HTTPException(400, "Employee id: letters, digits, '_' or '-', up to 32 characters (e.g. NV001)")
    if emp_id.lower() in PROTECTED:
        raise HTTPException(400, f"'{emp_id}' is reserved")
    return emp_id


@app.post("/api/people/{emp_id}/photos")
async def add_photos(emp_id: str, files: list[UploadFile] = File(...), name: str | None = Form(None)):
    """Create an employee (id + name + photos) or add photos to one."""
    existing = emp_id if (RAW_DIR / emp_id).is_dir() and ID_RE.match(emp_id) else None
    emp_id = existing or clean_id(emp_id)
    if emp_id in PROTECTED:
        raise HTTPException(400, f"Photos for '{emp_id}' are managed by hand (split by person)")
    if not files or len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(400, f"Send between 1 and {MAX_UPLOAD_FILES} photos")

    blobs = []
    for f in files:
        data = await f.read(MAX_PHOTO_BYTES + 1)
        if len(data) > MAX_PHOTO_BYTES:
            raise HTTPException(400, f"'{f.filename}' is larger than 15 MB")
        ext = sniff_ext(data[:16])
        if ext is None:
            raise HTTPException(400, f"'{f.filename}' is not a JPEG, PNG, WebP or BMP image")
        blobs.append((data, ext))

    d = RAW_DIR / emp_id
    is_new = not d.is_dir()
    emp = db.get_employee(emp_id)
    if is_new and len(blobs) < MIN_NEW_PHOTOS:
        raise HTTPException(400, f"A new employee needs at least {MIN_NEW_PHOTOS} photos (30-50 is better)")
    if emp is None:
        if not name:
            raise HTTPException(400, "A new employee needs a name")
        db.add_employee(emp_id, clean_name(name))
    elif name and clean_name(name) != emp["name"]:
        db.rename_employee(emp_id, clean_name(name))

    # <id>_<time>_<n>: sorts in capture order, which the block split relies on
    stamp = time.strftime("%Y%m%d_%H%M%S")
    d.mkdir(parents=True, exist_ok=True)
    for i, (data, ext) in enumerate(blobs, 1):
        (d / f"{emp_id}_{stamp}_{i:03d}{ext}").write_bytes(data)
    gallery = await refresh_gallery()
    return {"emp_id": emp_id, "name": db.get_employee(emp_id)["name"], "created": is_new,
            "added": len(blobs), "photos": len(photos(d)), "gallery": gallery,
            "next": "Matching model: ready now. Trained models: retrain in the Train tab."}


@app.get("/api/people/{emp_id}/photo")
def person_photo(emp_id: str):
    files = photos(emp_dir(emp_id))
    if not files:
        raise HTTPException(404, "No photos")
    return FileResponse(files[0])


class EmployeeEdit(BaseModel):
    name: str | None = None
    new_id: str | None = None


@app.patch("/api/people/{emp_id}")
async def edit_person(emp_id: str, body: EmployeeEdit):
    """Rename (database only, no retraining) or change the employee id (renames the folder)."""
    if emp_id in PROTECTED:
        raise HTTPException(400, f"'{emp_id}' cannot be edited")
    d = emp_dir(emp_id)
    sync_employees()
    if body.name is not None:
        db.rename_employee(emp_id, clean_name(body.name))
    if body.new_id and body.new_id.strip().upper() != emp_id:
        new = clean_id(body.new_id)
        if (RAW_DIR / new).exists() or db.get_employee(new):
            raise HTTPException(409, f"Employee id '{new}' already exists")
        d.rename(RAW_DIR / new)
        db.change_employee_id(emp_id, new)
        emp_id = new
        await refresh_gallery()
    return {**db.get_employee(emp_id)}


@app.delete("/api/people/{emp_id}")
async def delete_person(emp_id: str):
    if emp_id in PROTECTED:
        raise HTTPException(400, f"'{emp_id}' is needed for training and cannot be deleted")
    d = emp_dir(emp_id)
    n = len(photos(d))
    shutil.rmtree(d)
    db.delete_employee(emp_id)
    await refresh_gallery()
    return {"deleted": emp_id, "photos": n,
            "next": "Matching model: forgotten now. Trained models: retrain in the Train tab."}


# ---------------------------------------------------------------- training
# The Train button: forwarded to the training service, which runs dvc repro and
# then reloads the live API.
trainer = httpx.AsyncClient(base_url=TRAINER_URL, timeout=30, trust_env=False)


async def to_trainer(method: str, path: str, **kwargs) -> JSONResponse:
    try:
        r = await trainer.request(method, path, **kwargs)
    except httpx.HTTPError:
        raise HTTPException(502, "Training service is not running (start it with scripts/deploy.sh)") from None
    return JSONResponse(r.json(), status_code=r.status_code)


@app.post("/api/train")
async def train(request: Request):
    body = await request.body()
    return await to_trainer("POST", "/train", content=body or b"{}",
                            headers={"content-type": "application/json"})


@app.get("/api/train/status")
async def train_status():
    return await to_trainer("GET", "/status")


@app.get("/api/train/params")
async def train_params():
    return await to_trainer("GET", "/params")


@app.put("/api/train/params")
async def set_train_params(request: Request):
    return await to_trainer("PUT", "/params", content=await request.body(),
                            headers={"content-type": "application/json"})


@app.post("/api/train/cancel")
async def train_cancel():
    return await to_trainer("POST", "/cancel")
