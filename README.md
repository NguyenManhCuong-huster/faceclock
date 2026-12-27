# Faceclock

Face-recognition **attendance system** built as an MLOps project. A webcam page recognises an employee,
and when the model is confident enough it records a **check-in** (employee ID, name, time). The models
are **retrained over time**: adding or removing an employee in the web app and pressing *Train* runs the
DVC pipeline, registers new models in MLflow and puts them live without downtime.

> Based on [find-my-friend](https://github.com/dhamith99/find-my-friend) by Dhamith
> ([@dhamith99](https://github.com/dhamith99)). That project provides the training pipeline
> (DVC, Optuna, MLflow, 3 classifiers) and the FastAPI service. Faceclock adds the attendance features,
> a non-trained matching model, training from the web app and zero-downtime deployment
> (see [What Faceclock adds](#what-faceclock-adds)).

| | |
|---|---|
| Business case | Face check-in: employee ID → name → time, 10 s lock per person |
| Models | 3 trained classifiers (Custom CNN, MobileNetV3-small, ResNet18) + SFace embedding matching (no training) |
| Data versioning | DVC (`raw/` photos never go to GitHub) |
| Pipeline | `prepare → tune@model → final@model → compare` (DVC, re-runs only what changed) |
| Hyperparameter tuning | Optuna (TPE sampler, median pruner); can be switched off |
| Experiment tracking + registry | MLflow, `@champion` alias per model |
| Retraining | *Train* tab: pick models, epochs, early stopping, watch progress, cancel |
| Serving | FastAPI (models) + web app (webcam, people, training, attendance) |
| Attendance store | SQLite (Docker volume) |
| Deployment | Docker, **blue-green** behind nginx: the new version goes live only if it builds and passes a smoke test |

---

## How it works

```mermaid
flowchart TB
    subgraph web["Web app :8501"]
        direction LR
        VER["Verify<br/>webcam + check-in"]
        PPL["People<br/>add / edit / delete employees"]
        TRN["Train<br/>settings, progress, cancel"]
        ATT["Attendance<br/>by day, CSV export"]
    end

    PPL -- "photos" --> RAW[("raw/&lt;employee ID&gt;/<br/>(DVC tracked)")]
    PPL -- "ID + name" --> DB[("SQLite<br/>employees, attendance")]
    VER -- "frame (memory only)" --> API["Model API :8000<br/>3 @champion classifiers<br/>+ SFace matching"]
    VER -- "check-in" --> DB
    ATT --> DB

    TRN --> TR["Trainer :8600<br/>dvc repro"]
    TR --> PIPE["prepare → tune → final → compare"]
    RAW --> PIPE
    PIPE -- "register @champion" --> MLF[("MLflow<br/>tracking + registry :5000")]
    TR -- "POST /reload" --> API
    MLF --> API
    RAW -- "gallery, refreshed on change" --> API
```

### The retraining loop (the MLOps part)

1. **People tab**: add an employee (employee ID, full name, 30 webcam photos or uploaded files).
   Photos are saved to `raw/<employee ID>/`; the name lives in the database. The models are mapped by
   **employee ID**, so a name can be changed at any time.
2. **SFace match** recognises the new employee **at once** (its gallery is rebuilt from `raw/`).
   The People tab shows that the trained classifiers are *out of date*.
3. **Train tab**: choose which models to retrain and the settings, press *Train*. The trainer runs
   `dvc repro` for those models only, with live progress (stage, trial/seed, epoch, ETA) and a
   *Cancel* button.
4. Each `final@<model>` stage registers a new version in MLflow and moves `@champion` to it; the
   trainer then calls `POST /reload` and the API serves the new versions without restarting. If a new
   model fails to load, the API keeps serving the previous version.

### Four models

| Model | Type | Needs training | Score shown |
|---|---|---|---|
| **SFace match** (default for check-in) | OpenCV SFace face embeddings, cosine similarity to every photo of every employee | No | Best cosine similarity per employee |
| ResNet18 | Pretrained on ImageNet, fine-tuned | Yes | Softmax probability |
| MobileNetV3-small | Pretrained on ImageNet, fine-tuned | Yes | Softmax probability |
| Custom CNN | Trained from scratch | Yes | Softmax probability |

Below a threshold the answer is `unknown` (classifiers: probability 0.6; SFace: cosine 0.363). Both
can be changed live in the Verify tab.

### Check-in rules

- The Verify tab picks one model to decide check-ins (SFace match by default) and a **check-in
  threshold** for it (saved per model, since probabilities and cosine similarities are on different
  scales).
- A check-in is written only if the face is recognised as an employee with a score ≥ the threshold.
- After a check-in the same employee is **locked for 10 s** (`CHECKIN_COOLDOWN_S`), so a person
  standing in front of the camera is recorded once, not five times a second. The lock is enforced in
  the database transaction, so it also holds with several browsers open.
- **Verification frames are never stored.** They are processed in memory and dropped; only training
  photos added in the People tab are saved. `logs/predictions.jsonl` keeps numbers only (time, model,
  label, confidence, latency) for the monitoring panel.

### Training settings (Train tab → `params.yaml`)

**1 · Hyperparameter search (Optuna)**: optional. When on, each model tries several combinations of
learning rate, weight decay, dropout, batch size and (pretrained models) frozen backbone, each a short
run scored on the validation set.

| Setting | Meaning |
|---|---|
| Trials | Combinations tried per model |
| Max epochs | Epoch limit of one trial |
| Patience | Stop a trial after this many epochs without improvement (early stopping) |
| Prune after epoch | From this epoch, stop a trial that is worse than the median of earlier trials (from the 6th trial on) |

When off, no trials run and step 2 uses the fixed values in `params.yaml → train.models`.

**2 · Final training**: trains with the chosen settings once per seed, evaluates on the test set and
registers the seed with the best **validation** score as `@champion`.

| Setting | Meaning |
|---|---|
| Max epochs | Epoch limit of the final training |
| Patience | Early stopping |
| Seeds | One training per seed; more seeds = more reliable numbers, longer run |

Presets: *Quick test*, *Balanced*, *Full*. The page estimates the run time from the settings.

### Data and split

- One folder per employee in `raw/` plus `unknown/` (photos of other people, for the stranger class).
- Every photo goes through the same face detector as the live app (OpenCV YuNet): the largest face is
  cropped with a 20% margin and resized to 224 × 224.
- The split avoids leakage: burst photos of an employee are split **in order** (70% train, 15%
  validation, 15% test), and `unknown` is split **by person**, so the test set contains a stranger the
  models have never seen.

### Data versions (DVC)

Git keeps only `raw.dvc` (an md5 of the whole `raw/` folder) and `dvc.lock` (the md5 of every stage's
inputs and outputs); the photos themselves live in the DVC cache and in the DVC remote.

- **Remote:** `../dvc-storage`, the folder next to the project (`.dvc/config`; the path is relative to
  `.dvc/`). The trainer container mounts it at `/dvc-storage`. Use another remote with
  `dvc remote add -d storage <url>` (S3, Google Drive, SSH, ...).
- **After every training** the trainer runs `dvc push`, so the photos and face crops the new models were
  trained on are stored in the remote. The result is in `GET /status` (`data_version`, `data_push`) and on
  Grafana page 5.
- **Each MLflow run** logs `data_md5` (the md5 of the face crops `data/` from `dvc.lock`), which links a
  model version to its data version.
- `raw.dvc`, `dvc.lock` and `reports/` change after a training; commit them to record that version in Git.

```bash
git log --oneline -- raw.dvc                 # data versions in Git history
dvc diff HEAD~1                              # which photos were added / removed since that commit
dvc data status                              # raw/ changed but not yet recorded?
git checkout <commit> raw.dvc dvc.lock && dvc checkout    # go back to an old version (dvc pull if missing)
```

---

## Results

Current data: 4 employees + `unknown`; train 154, validation 38, test 37 face crops. Trained with the
hyperparameter search **off** (fixed settings, 15 epochs, seed 42):

| Model | Test accuracy | Test macro-F1 | CPU latency | Size |
|---|---|---|---|---|
| **ResNet18** | **0.946** | **0.925** | 50.5 ms | 44.8 MB |
| MobileNetV3-small | 0.595 | 0.557 | 12.0 ms | 6.2 MB |
| Custom CNN | 0.351 | 0.376 | 61.3 ms | 4.7 MB |
| SFace match (no training) | 0.989 leave-one-out on 179 photos; the 2 misses were answered `unknown`, no employee was mistaken for another | n/a | ~50 ms | 37 MB |

![Model comparison](reports/evaluation/comparison.png)

- **SFace match is the most reliable and needs no training**, which is why it decides check-ins by
  default. It was trained on millions of faces, so it generalises to new people from a few photos.
- **ResNet18 is the best trained classifier.** Pretrained features + fine-tuning work well on small data.
- **MobileNetV3 and the custom CNN need the hyperparameter search** (or more epochs). With default
  settings and 15 epochs they underfit; the custom CNN starts from random weights and suffers most.
- Per-model curves and confusion matrices: [`reports/evaluation/`](reports/evaluation).

---

## Getting started

### Requirements

- Docker with Compose v2 (tested with Docker Desktop on Windows 10 + Git Bash, and on Linux)
- Python 3.12 venv on the host only to run the pipeline outside Docker (optional)

### First run

```bash
git clone https://github.com/NguyenManhCuong-huster/faceclock.git
cd faceclock
python -m venv .venv && source .venv/bin/activate     # Windows Git Bash: source .venv/Scripts/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
bash scripts/setup.sh                                  # requirements + face models

# photos: one folder per employee ID, plus unknown/
#   raw/NV001/*.jpg  raw/NV002/*.jpg ...  raw/unknown/*.jpg
dvc add raw
bash scripts/run_pipeline.sh                           # first training -> mlflow.db, mlartifacts/
bash scripts/deploy.sh                                 # build + start everything
```

The photos are private and are not on GitHub. Employees can also be added later from the web app.

| | |
|---|---|
| Web app | http://127.0.0.1:8501 |
| Model API docs | http://127.0.0.1:8000/docs |
| MLflow UI + registry | http://127.0.0.1:5000 |

### Zero-downtime deploy (blue-green)

```bash
bash scripts/deploy.sh            # build the idle color, start it, smoke test, switch nginx, stop the old one
bash scripts/deploy.sh rollback   # switch back to the previous color
bash scripts/deploy.sh status
bash scripts/docker_down.sh       # stop everything (the attendance database volume is kept)
```

- Two Compose projects (`fmf-blue`, `fmf-green`) each run MLflow, the API and the app; `fmf-proxy`
  (nginx) sends traffic to the live one. The switch is an `nginx -s reload`: open connections finish
  and no request fails.
- If the build fails, the new color is not healthy, or the smoke test (app → API → MLflow, models
  loaded) fails, the deploy stops and the current version keeps serving.
- The trainer (`fmf-trainer`) runs outside the colors and is only rebuilt when no training is running.
  A deploy refuses to start while training runs (`FORCE=1` to override): two stacks + a build +
  training can run a small Docker VM out of memory.
- Ports: `MLFLOW_PORT`, `API_PORT`, `APP_PORT` (default 5000, 8000, 8501), bound to 127.0.0.1.

### Monitoring (Prometheus + Grafana)

```bash
bash scripts/monitoring.sh up       # start / update; Grafana http://127.0.0.1:3300, Prometheus http://127.0.0.1:9090
bash scripts/monitoring.sh status   # containers + scrape targets
bash scripts/monitoring.sh down     # stop (the collected data is kept)
```

A separate Compose project (`fmf-monitoring`, [deploy/monitoring.compose.yml](deploy/monitoring.compose.yml)),
independent of blue-green: deploys work the same whether it runs or not. Grafana opens without
login (admin / `GRAFANA_ADMIN_PASSWORD` to edit) on six linked pages (buttons at the top):

| Page | Shows |
|---|---|
| 1. Tổng quan | live color, models loaded, requests/s, p95 `/predict`, check-ins, training, scans per minute, VM memory, firing alerts |
| 2. Model & dự đoán | served @champion versions + test F1, predictions per model, mean confidence, `unknown` rate, confidence heatmap, inference time, no-face rate |
| 3. Chấm công | check-in decisions per minute, check-ins per employee, training photos per employee, success rate |
| 4. API & web app | requests per endpoint, p50 / p95 response time, error codes |
| 5. Huấn luyện lại | state, progress, ETA, stage, results, memory and CPU while training |
| 6. Tài nguyên | CPU / memory / network per container, VM memory, container table (health, restarts, OOM kill) |

```bash
bash scripts/demo_traffic.sh        # 10 min of photos from raw/ through the app, so the graphs have data (no check-ins)
CHECKIN=1 bash scripts/demo_traffic.sh   # also check in (writes to the attendance database)
```

| Source | Metrics |
|---|---|
| API `/metrics` | requests and latency per endpoint, predictions per model and label, confidence histogram, `unknown` rate, no-face frames, inference time per model, served version and test F1 of each @champion |
| App `/metrics` | check-in decisions (recorded / cooldown / unknown / below threshold / no face), check-ins per employee, employees, training photos per employee, failed calls to the API |
| Trainer `/metrics` | training running, progress, ETA, stage, results (succeeded / failed / cancelled), last success |
| docker-exporter | CPU, memory (working set and anon), network, healthcheck, restarts, OOM kill of every `fmf-*` container |
| node-exporter | memory and CPU of the Docker VM (the limit that killed training with exit 137) |

- Both colors are scraped; the one not deployed is `down`, the live one is `up`. The dashboard marks
  training periods (orange) and color switches (blue) on every graph.
- Alert rules ([deploy/monitoring/alerts.yml](deploy/monitoring/alerts.yml), shown at `:9090/alerts` and
  at the bottom of the dashboard): API / app / trainer down, no model loaded, model load errors,
  unhealthy or restarting container, OOM kill, p95 `/predict` > 1 s, > 5% 5xx, VM memory > 90%,
  `unknown` rate > 50% or mean confidence < 0.5 under real traffic (data drift → retrain),
  failed or > 3 h training.
- The pages are generated by [deploy/monitoring/grafana/make_dashboard.py](deploy/monitoring/grafana/make_dashboard.py)
  (`monitoring.sh up` runs it; Grafana picks up changes within 10 s); edit panels there, not in the UI.
- cAdvisor is not used: with Docker Desktop's containerd image store it cannot name containers, so a
  small exporter reads the Docker API (GET only, `fmf-*` containers only).
- Metrics are kept 15 days (at most 1 GB). App counters restart from 0 after a deploy; `rate()` and
  `increase()` handle that.

### Configuration

| Variable | Default | Meaning |
|---|---|---|
| `MATCH_THRESHOLD` | 0.363 | SFace cosine below which the answer is `unknown` |
| `CHECKIN_COOLDOWN_S` | 10 | Seconds an employee is locked after a check-in |
| `CHECKIN_MODEL` / `CHECKIN_THRESHOLD` | `sface_match` / 0.6 | Server defaults when the page does not send its own |
| `GRAFANA_PORT` / `PROMETHEUS_PORT` / `GRAFANA_ADMIN_PASSWORD` | 3300 / 9090 / admin | Monitoring stack |
| `params.yaml` | | Data, face detection, training, tuning (`tune.enabled`), final training, serving |

### Without Docker (three terminals)

```bash
bash scripts/start_mlflow.sh    # http://127.0.0.1:5000
bash scripts/serve_api.sh       # http://127.0.0.1:8000/docs
bash scripts/serve_app.sh       # http://127.0.0.1:8501
```

### Tests

```bash
python -m pytest -q
```

---

## API

**Model API** (`:8000`): `POST /predict?model=<name>`, `POST /predict_all`, `GET /models`,
`GET /health`, `GET /stats`, `POST /reload` (load new `@champion` versions and refresh the SFace
gallery), `POST /gallery/refresh`.

**Web app** (`:8501/api`):

| Endpoint | |
|---|---|
| `POST /api/predict?model=&checkin=1&checkin_model=&checkin_threshold=` | Recognise a frame, optionally record a check-in (`recorded`, `cooldown`, `below_threshold`, `unknown`, …) |
| `GET /api/attendance?day=YYYY-MM-DD&tz_offset=&emp_id=` | Check-ins of a day |
| `GET /api/people` | Employees, photo counts, which models know them, out-of-date models |
| `POST /api/people/{emp_id}/photos` | Add an employee / more photos (form: `files`, `name`) |
| `PATCH /api/people/{emp_id}` | Rename, or change the employee ID (moves photos and history) |
| `DELETE /api/people/{emp_id}` | Delete an employee and their photos (check-ins are kept) |
| `GET/PUT /api/train/params`, `POST /api/train`, `GET /api/train/status`, `POST /api/train/cancel` | Training |

---

## Project structure

```
faceclock/
├── raw/                      photos, raw/<employee ID>/ (DVC, not in Git)
├── data/                     face crops + train/val/test tensors (DVC output)
├── assets/                   YuNet face detector, SFace recogniser (downloaded)
├── params.yaml               every setting
├── dvc.yaml / dvc.lock       pipeline stages and their exact versions
├── raw.dvc                   md5 of raw/ (the data version); remote: ../dvc-storage
├── src/
│   ├── data/                 face.py (detect + crop), make_dataset.py, dataset.py
│   ├── models/               custom_cnn.py, factory.py
│   ├── train.py              training loop + MLflow logging
│   ├── tune.py               Optuna study per model (or fixed settings)
│   ├── evaluate.py           final training, test evaluation, registry
│   ├── compare.py            comparison table and figures
│   ├── matching.py           SFace gallery matcher (no training)
│   └── inference.py          shared prediction code
├── serving/api.py            model API
├── app/                      web app: server.py, db.py (SQLite), static/index.html
├── trainer/server.py         training service (dvc repro, progress, cancel)
├── deploy/                   nginx proxy, trainer and monitoring compose files
│   └── monitoring/           Prometheus config + alerts, Grafana dashboard, docker-exporter
├── docker/                   Dockerfiles (mlflow, api, app, trainer)
├── docker-compose.yml        one color (blue or green)
├── scripts/                  deploy.sh, monitoring.sh, demo_traffic.sh, setup, pipeline, serving
├── tests/
└── reports/                  metrics (JSON) and figures
```

---

## Limitations

- **Lighting and setting.** Each person's photos come from one session, so the trained classifiers
  partly learn that setting; the test set comes from the same sessions. SFace is much more robust
  because it was trained on millions of faces.
- **No liveness check.** A photo of an employee held up to the camera can be recognised. A real
  deployment needs anti-spoofing (depth/IR camera or a liveness model).
- **One face at a time.** Only the largest face in the frame is recognised.
- **Small validation set.** With ~38 images, one mistake moves accuracy by ~3%, so epoch selection is
  noisy.

---

## What Faceclock adds

Compared with [find-my-friend](https://github.com/dhamith99/find-my-friend):

- Employee database (employee ID, name) and attendance log with check-in threshold and 10 s lock;
  models map to employee IDs instead of names.
- SFace embedding matching as a fourth model that needs no training.
- Web app tabs: Verify, People (add/edit/delete with webcam capture), Train, Attendance (CSV export).
- Training service: retrain chosen models from the browser, editable settings, optional Optuna search,
  progress with ETA, cancel, automatic API reload.
- Blue-green deployment behind nginx, smoke test, rollback; safer model reload (keeps the old version
  if a new one fails to load).

## Credits

Original project, training pipeline and model code: Dhamith ([@dhamith99](https://github.com/dhamith99)),
[find-my-friend](https://github.com/dhamith99/find-my-friend).
Attendance system and MLOps extensions: Nguyen Manh Cuong
([@NguyenManhCuong-huster](https://github.com/NguyenManhCuong-huster)).
Face models: [OpenCV Zoo](https://github.com/opencv/opencv_zoo) (YuNet, SFace).
