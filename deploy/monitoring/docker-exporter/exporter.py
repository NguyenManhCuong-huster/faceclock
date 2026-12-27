"""
Per-container resource metrics for Prometheus, read from the Docker API.

The same numbers `docker stats` shows, plus health and restart state, for the
containers whose name starts with NAME_PREFIX (default "fmf-"). Other
containers on the machine are never read.

Why not cAdvisor: on Docker Desktop with the containerd image store cAdvisor
cannot map cgroups to containers ("failed to identify the read-write layer"),
so it reports no container names. The Docker API works everywhere.

The exporter only sends GET requests. Metrics are collected when Prometheus
scrapes (every 15 s), one "one-shot" stats call per container.

    GET /metrics on port 9417
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

from prometheus_client import start_http_server
from prometheus_client.core import REGISTRY, CounterMetricFamily, GaugeMetricFamily

SOCKET = os.environ.get("DOCKER_SOCKET", "/var/run/docker.sock")
PREFIX = os.environ.get("NAME_PREFIX", "fmf-")
PORT = int(os.environ.get("PORT", 9417))
HEALTH = {"healthy": 1, "starting": 0.5, "unhealthy": 0, "none": -1}


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self):
        super().__init__("docker", timeout=10)

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(10)
        self.sock.connect(SOCKET)


def get(path: str):
    c = UnixHTTP()
    try:
        c.request("GET", path)
        r = c.getresponse()
        body = r.read()
        if r.status != 200:
            raise RuntimeError(f"GET {path} -> {r.status}")
        return json.loads(body)
    finally:
        c.close()


def one(cid: str) -> tuple[dict, dict]:
    return (get(f"/containers/{cid}/json"),
            get(f"/containers/{cid}/stats?stream=false&one-shot=true"))


def project_of(info: dict) -> str:
    return info["Config"].get("Labels", {}).get("com.docker.compose.project", "")


class DockerCollector:
    def collect(self):
        t0 = time.time()
        g = lambda n, d, extra=(): GaugeMetricFamily(n, d, labels=["name", "project", *extra])
        c = lambda n, d, extra=(): CounterMetricFamily(n, d, labels=["name", "project", *extra])
        up = GaugeMetricFamily("fmf_docker_exporter_up", "1 if the Docker API answered")
        running = g("fmf_container_running", "1 while the container is running")
        health = g("fmf_container_health", "healthcheck: 1 healthy, 0.5 starting, 0 unhealthy, -1 no healthcheck")
        restarts = g("fmf_container_restarts", "restart count reported by Docker")
        oom = g("fmf_container_oom_killed", "1 if the last exit was an out-of-memory kill")
        started = g("fmf_container_start_time_seconds", "unix time the container last started")
        cpu = c("fmf_container_cpu_seconds", "CPU time used by the container")
        cpus = g("fmf_container_cpus", "CPUs available to the container")
        mem = g("fmf_container_memory_working_set_bytes",
                "memory in use, page cache excluded (the number docker stats shows)")
        rss = g("fmf_container_memory_anon_bytes", "anonymous memory (heap, tensors) - what an OOM kill frees")
        limit = g("fmf_container_memory_limit_bytes", "memory limit (the whole VM if no limit is set)")
        rx = c("fmf_container_network_receive_bytes", "bytes received")
        tx = c("fmf_container_network_transmit_bytes", "bytes sent")
        pids = g("fmf_container_pids", "processes / threads in the container")
        scrape = GaugeMetricFamily("fmf_docker_exporter_scrape_seconds", "time to read all containers")
        try:
            flt = urllib.parse.quote(json.dumps({"name": [PREFIX]}))
            listed = [x for x in get(f"/containers/json?all=true&filters={flt}")
                      if any(n.lstrip("/").startswith(PREFIX) for n in x["Names"])]
            up.add_metric([], 1)
        except Exception:
            up.add_metric([], 0)
            yield up
            return
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda x: _safe(one, x["Id"]), listed))
        for res in results:
            if res is None:
                continue
            info, st = res
            name = info["Name"].lstrip("/")
            lab = [name, project_of(info)]
            state = info["State"]
            is_running = state.get("Running", False)
            running.add_metric(lab, 1 if is_running else 0)
            health.add_metric(lab, HEALTH.get((state.get("Health") or {}).get("Status", "none"), -1))
            restarts.add_metric(lab, info.get("RestartCount", 0))
            oom.add_metric(lab, 1 if state.get("OOMKilled") else 0)
            started.add_metric(lab, _ts(state.get("StartedAt")))
            if not is_running:
                continue
            cs = st.get("cpu_stats") or {}
            cpu.add_metric(lab, (cs.get("cpu_usage") or {}).get("total_usage", 0) / 1e9)
            cpus.add_metric(lab, cs.get("online_cpus") or 0)
            ms = st.get("memory_stats") or {}
            stats = ms.get("stats") or {}
            inactive = stats.get("inactive_file", stats.get("total_inactive_file", 0))
            mem.add_metric(lab, max(0, ms.get("usage", 0) - inactive))
            rss.add_metric(lab, stats.get("anon", stats.get("rss", 0)))
            limit.add_metric(lab, ms.get("limit", 0))
            nets = (st.get("networks") or {}).values()
            rx.add_metric(lab, sum(n.get("rx_bytes", 0) for n in nets))
            tx.add_metric(lab, sum(n.get("tx_bytes", 0) for n in nets))
            pids.add_metric(lab, (st.get("pids_stats") or {}).get("current", 0))
        scrape.add_metric([], time.time() - t0)
        yield from (up, running, health, restarts, oom, started, cpu, cpus, mem, rss, limit,
                    rx, tx, pids, scrape)


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return None          # the container went away between list and inspect


def _ts(iso: str | None) -> float:
    from datetime import datetime
    if not iso or iso.startswith("0001"):
        return 0
    try:
        return datetime.fromisoformat(iso[:26].rstrip("Z") + "+00:00").timestamp()
    except ValueError:
        return 0


if __name__ == "__main__":
    REGISTRY.register(DockerCollector())
    start_http_server(PORT)
    print(f"docker-exporter on :{PORT}, containers named {PREFIX}*", flush=True)
    while True:
        time.sleep(3600)
