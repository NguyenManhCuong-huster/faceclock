"""
Face matching without training: OpenCV SFace (an ArcFace-style face embedding
network, ONNX) compares a face with every photo in raw/<employee id>/.

    gallery  = one 128-d embedding per photo, built from raw/ (unknown/ is skipped)
    match    = cosine similarity with every photo; per person the best photo counts
    decision = the best person if the similarity >= threshold, else "unknown"

Adding or deleting a person only needs refresh() - no training, no new model
version. Embeddings are cached per file (path, size, mtime), so a refresh only
reads photos that are new or changed.

It sits next to the three trained classifiers in the API under the model name
"sface_match" and answers in the same format.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MATCH_NAME = "sface_match"
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SKIP = {"unknown"}            # strangers are not people to match against


class GalleryMatcher:
    def __init__(self, model_path: str, raw_dir: str, detector, threshold: float = 0.363):
        # 0.363 is the cosine threshold OpenCV publishes for SFace (LFW).
        self.recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")
        self.raw_dir = Path(raw_dir)
        self.detector = detector
        self.threshold = threshold
        self._cache: dict[str, tuple[tuple, np.ndarray | None]] = {}   # path -> (stat key, emb)
        self._lock = threading.Lock()
        self.embeddings = np.zeros((0, 128), np.float32)
        self.labels: list[str] = []
        self.skipped: list[str] = []
        self.updated = 0.0
        self.refresh()

    # ---------------------------------------------------------------- gallery
    def embed(self, rgb: np.ndarray, row: np.ndarray) -> np.ndarray:
        """Aligned 112x112 face -> L2-normalised 128-d embedding."""
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        aligned = self.recognizer.alignCrop(bgr, row)
        feat = self.recognizer.feature(aligned).reshape(-1).astype(np.float32)
        return feat / (np.linalg.norm(feat) + 1e-9)

    def _embed_file(self, path: Path) -> np.ndarray | None:
        try:
            img = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        except Exception:
            return None
        row = self.detector.largest_face_row(img)
        return None if row is None else self.embed(img, row)

    def refresh(self) -> dict:
        """Re-scan raw/. Only new or changed photos are embedded again."""
        with self._lock:
            t = time.perf_counter()
            seen, embs, labels, skipped = set(), [], [], []
            people = sorted(d for d in self.raw_dir.iterdir()
                            if d.is_dir() and d.name not in SKIP and not d.name.startswith(".")) \
                if self.raw_dir.is_dir() else []
            for d in people:
                for p in sorted(d.rglob("*")):
                    if not p.is_file() or p.suffix.lower() not in PHOTO_EXTS:
                        continue
                    st = p.stat()
                    key, k = (st.st_size, st.st_mtime_ns), str(p)
                    seen.add(k)
                    if k not in self._cache or self._cache[k][0] != key:
                        self._cache[k] = (key, self._embed_file(p))
                    emb = self._cache[k][1]
                    if emb is None:
                        skipped.append(str(p.relative_to(self.raw_dir)))
                        continue
                    embs.append(emb)
                    labels.append(d.name)
            for k in set(self._cache) - seen:       # deleted photos
                del self._cache[k]
            self.embeddings = np.vstack(embs) if embs else np.zeros((0, 128), np.float32)
            self.labels, self.skipped = labels, skipped
            self.updated = time.time()
            return {"people": len(set(labels)), "photos": len(labels), "no_face": len(skipped),
                    "seconds": round(time.perf_counter() - t, 2)}

    # ---------------------------------------------------------------- serving
    @property
    def classes(self) -> list[str]:
        return sorted(set(self.labels))

    @property
    def version(self) -> str:
        return f"{len(self.labels)} photos"

    def match(self, rgb: np.ndarray, row: np.ndarray | None, threshold: float | None = None) -> dict:
        threshold = self.threshold if threshold is None else threshold
        t = time.perf_counter()
        best: dict[str, float] = {}
        if row is not None and len(self.labels):
            sims = self.embeddings @ self.embed(rgb, row)
            for lbl, s in zip(self.labels, sims.tolist()):
                if s > best.get(lbl, -1.0):
                    best[lbl] = s
        top = max(best, key=best.get) if best else "unknown"
        sim = best.get(top, 0.0)
        label = top if best and sim >= threshold else "unknown"
        return {
            "model": MATCH_NAME, "version": self.version,
            "label": label, "raw_label": top, "confidence": round(max(0.0, sim), 4),
            "below_threshold": bool(best) and sim < threshold, "threshold": threshold,
            # best cosine similarity per person (not probabilities - they do not sum to 1)
            "probabilities": {c: round(max(0.0, v), 4) for c, v in sorted(best.items())},
            "latency_ms": round((time.perf_counter() - t) * 1000, 2),
            "score": "cosine similarity",
        }


def from_env(detector) -> GalleryMatcher | None:
    """The matcher, if its model file and raw/ are available (they are in Docker)."""
    model = os.environ.get("SFACE_MODEL_PATH", "assets/face_recognition_sface_2021dec.onnx")
    raw = os.environ.get("RAW_DIR", "raw")
    if not Path(model).exists():
        return None
    return GalleryMatcher(model, raw, detector, float(os.environ.get("MATCH_THRESHOLD", 0.363)))
