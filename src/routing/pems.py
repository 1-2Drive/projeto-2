"""Caltrans PeMS District 7 (Los Angeles) public feeds and live CHP incidents (no account needed).

* Clearinghouse daily ``station_5min`` files: 5-minute speed of every loop-detector station, with the number of
  raw samples behind it. ``samples == 0`` means PeMS *imputed* the value (no working detector), so only rows with
  samples are treated as measured.
* Live ``5minagg`` files: the same 5-minute aggregates for the last hour, refreshed every 5 minutes.
* Caltrans QuickMap ``chp-only.kml``: the CHP incidents open right now (live only, no public history).
"""

from __future__ import annotations

import gzip
import html
import io
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from .real_traffic import MPH_TO_KMH, N_LAGS, MetrLA

PEMS = "https://pems.dot.ca.gov"
LIVE_DIR = f"{PEMS}/feeds/D7/Data/5min/"
CLHOUSE = PEMS + "/feeds/clhouse/d07/{y}/{m:02d}/text/station_5min/d07_text_station_5min_{y}_{m:02d}_{d:02d}.txt.gz"
CHP_KML = "https://quickmap.dot.ca.gov/data/chp-only.kml"
UA = {"User-Agent": "Mozilla/5.0"}
MODEL_2026 = Path(__file__).resolve().parents[2] / "data/processed/pems2026_models.joblib"  # scripts/validate_pems_2026.py


def load_model_2026(path: Path = MODEL_2026) -> Optional[dict]:
    """The +15/+30 min models retrained on PeMS 2026 with their 2026 tables, or None (live then uses the 2012 model)."""
    return joblib.load(path) if path.exists() else None


def fetch(url: str, timeout: float = 30.0) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


# ---- Clearinghouse station_5min -------------------------------------------------------
def parse_station_5min(lines: Iterable[str], keep: Optional[set] = None) -> Iterator[Tuple[datetime, str, float, int]]:
    """(time, station, speed km/h or NaN, raw samples) per row; ``keep`` limits the stations."""
    for line in lines:
        f = line.split(",", 12)
        if len(f) < 12 or (keep is not None and f[1] not in keep):
            continue
        speed = float(f[11]) * MPH_TO_KMH if f[11] else float("nan")
        yield datetime.strptime(f[0], "%m/%d/%Y %H:%M:%S"), f[1], speed, int(f[7] or 0)


def day_file(y: int, m: int, d: int) -> bytes:
    return fetch(CLHOUSE.format(y=y, m=m, d=d), timeout=180.0)


def station_matrix(rows: Iterable[Tuple[datetime, str, float, int]], ids: Sequence[str], index: pd.DatetimeIndex):
    """Speed matrix (T, S) in km/h (NaN = no value) and the measured mask (T, S) on a fixed 5-minute index."""
    col = {s: j for j, s in enumerate(ids)}
    pos = {t: i for i, t in enumerate(index)}
    X = np.full((len(index), len(ids)), np.nan)
    M = np.zeros((len(index), len(ids)), dtype=bool)
    for t, sid, v, n in rows:
        i = pos.get(pd.Timestamp(t))
        if i is None:
            continue
        X[i, col[sid]] = v
        M[i, col[sid]] = n > 0 and np.isfinite(v)
    return X, M


# ---- live 5-minute aggregates ------------------------------------------------------------
def parse_5minagg(text: str) -> Tuple[pd.Timestamp, Dict[str, Tuple[float, int]]]:
    """Live file: first line the (local) time, then ``id, flow, occ, speed mph, vmt, vht, q, tti, delay, samples, %obs``."""
    lines = text.strip().splitlines()
    ts = pd.Timestamp(datetime.strptime(lines[0].strip(), "%m/%d/%Y %H:%M:%S"))
    out = {}
    for line in lines[1:]:
        f = line.split(",")
        if len(f) < 11:
            continue
        speed = float(f[3]) * MPH_TO_KMH if f[3] else float("nan")
        out[f[0]] = (speed, int(f[9] or 0))
    return ts, out


def live_files() -> List[str]:
    """Names of the 5-minute files of the last hour, oldest first."""
    return sorted(set(re.findall(r"5minagg_\d{14}\.txt", fetch(LIVE_DIR).decode())))


# ---- CHP incidents (QuickMap) --------------------------------------------------------------
@dataclass
class Incident:
    id: str
    kind: str
    time: str
    where: str
    lat: float
    lon: float

    def to_json(self) -> dict:
        return {"id": self.id, "type": self.kind, "time": self.time, "where": self.where, "lat": self.lat, "lon": self.lon}


_PLACEMARK = re.compile(r"<Placemark>(.*?)</Placemark>", re.S)
_ID = re.compile(r"CHP Incident\s+([^\s<]+)")
_TITLE = re.compile(r'<h2 class="iw-title">(.*?)</h2>', re.S)
_TEXT = re.compile(r'<p class="iw-text">(.*?)</p>', re.S)
_POINT = re.compile(r"<coordinates>\s*([-\d.]+),([-\d.]+)")


def parse_chp_kml(text: str, bbox: Optional[Tuple[float, float, float, float]] = None) -> List[Incident]:
    """Incidents of the KML, deduplicated by CHP id; ``bbox`` = (lat_min, lat_max, lon_min, lon_max)."""
    out: Dict[str, Incident] = {}
    for pm in _PLACEMARK.findall(text):
        mid, mt, mp = _ID.search(pm), _TITLE.search(pm), _POINT.search(pm)
        if not (mid and mt and mp):
            continue
        lon, lat = float(mp.group(1)), float(mp.group(2))
        if bbox and not (bbox[0] <= lat <= bbox[1] and bbox[2] <= lon <= bbox[3]):
            continue
        first = _TEXT.search(pm)
        parts = [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in re.split(r"<br\s*/?>", first.group(1))] if first else []
        when = re.sub(r"\s+", " ", parts[0]) if parts else ""
        out.setdefault(mid.group(1), Incident(mid.group(1), html.unescape(mt.group(1)).strip(), when,
                                              parts[1] if len(parts) > 1 else "", lat, lon))
    return list(out.values())


def gunzip_lines(blob: bytes) -> Iterator[str]:
    with gzip.open(io.BytesIO(blob), "rt") as fh:
        yield from fh


# ---- live sensors in the METR-LA layout ---------------------------------------------------
MEASURED, IMPUTED, FALLBACK = 2, 1, 0  # where a live value comes from: raw samples, PeMS imputation, last value/history


class LiveView(MetrLA):
    """The live PeMS feed laid out like METR-LA (same 207 columns, 5-minute rows), so the forecaster, the trip replay
    and its re-planning run on today's sensors unchanged. A station without raw samples carries the PeMS imputed speed
    (flagged); one with no value at all keeps its last value, or the historical average of that moment (2026 tables when
    the retrained model is loaded, else 2012). The feed only lists its last hour, so the lag window before the first
    sample is that average (``padded``)."""

    def __init__(self, ds: MetrLA, hist_tab: Optional[np.ndarray] = None, sensor_mean: Optional[np.ndarray] = None):  # noqa: D107
        self.sensor_ids, self.S, self.free_flow = ds.sensor_ids, ds.S, ds.free_flow
        self.hist_tab = ds.hist_tab if hist_tab is None else hist_tab
        self.sensor_mean = ds.sensor_mean if sensor_mean is None else sensor_mean
        self.lat, self.lon, self.adjacency = ds.lat, ds.lon, ds.adjacency
        self.index = pd.DatetimeIndex([])
        self.X = np.zeros((0, self.S))
        self.source = np.zeros((0, self.S), dtype=np.int8)
        self.T = 0
        self.padded = 0
        self._calendar()

    def _calendar(self) -> None:
        start = self.index[0] if self.T else pd.Timestamp("2026-01-01")
        ext = pd.date_range(start, periods=self.T + N_LAGS, freq="5min")
        self.tod = (ext.hour * 12 + ext.minute // 5).to_numpy()
        self.dow = np.asarray(ext.day_of_week)
        self.dtype = (self.dow >= 5).astype(int)

    def add(self, ts: pd.Timestamp, readings: Dict[str, Tuple[float, int]]) -> bool:
        """Append the sample of time ``ts`` (missing 5-minute rows before it repeat the last one). False if not newer."""
        ts = ts.floor("5min")
        if self.T and ts <= self.index[-1]:
            return False
        rows, src, stamps = [], [], []
        if not self.T:  # the model's lag window before the first sample: the usual speed of each of those moments
            for back in pd.date_range(ts - pd.Timedelta(minutes=5 * (N_LAGS - 1)), ts - pd.Timedelta(minutes=5), freq="5min"):
                rows.append(self.hist_tab[int(back.day_of_week >= 5), back.hour * 12 + back.minute // 5])
                src.append(np.full(self.S, FALLBACK, dtype=np.int8))
                stamps.append(back)
            self.padded = len(rows)
        else:
            for gap in pd.date_range(self.index[-1] + pd.Timedelta(minutes=5), ts - pd.Timedelta(minutes=5), freq="5min"):
                rows.append(self.X[-1])
                src.append(np.full(self.S, FALLBACK, dtype=np.int8))
                stamps.append(gap)
        prev = self.X[-1] if self.T else self.hist_tab[int(ts.day_of_week >= 5), ts.hour * 12 + ts.minute // 5]
        row, s = prev.copy(), np.full(self.S, FALLBACK, dtype=np.int8)
        for j, sid in enumerate(self.sensor_ids):
            speed, samples = readings.get(sid, (float("nan"), 0))
            if np.isfinite(speed) and speed > 0:
                row[j], s[j] = speed, MEASURED if samples > 0 else IMPUTED
        rows.append(row)
        src.append(s)
        stamps.append(ts)
        # New arrays first, the row count last: a reader never sees T beyond the data.
        self.index = self.index.append(pd.DatetimeIndex(stamps))
        self.X = np.vstack([self.X, np.asarray(rows)])
        self.source = np.vstack([self.source, np.asarray(src)])
        self.T = len(self.index)
        self._calendar()
        return True

    def counts(self) -> Dict[str, int]:
        last = self.source[-1] if self.T else np.zeros(self.S)
        return {"measured": int((last == MEASURED).sum()), "imputed": int((last == IMPUTED).sum()),
                "fallback": int((last == FALLBACK).sum())}


class PemsLive:
    """Background poller of the live PeMS District 7 feed (every minute) and of the CHP incidents (every 2 min)."""

    def __init__(self, ds: MetrLA, bbox: Tuple[float, float, float, float], lock: Optional[threading.Lock] = None,
                 poll_s: float = 60.0, chp_s: float = 120.0, model_2026: Optional[dict] = None):
        m = model_2026 or {}
        self.view = LiveView(ds, m.get("hist_tab"), m.get("sensor_mean"))
        self.model = m.get("models", {}).get(15)  # None: the METR-LA 2012 model forecasts the live sensors
        self.model_info = ({"name": "HistGB retrained on PeMS 2026", "trained_on": m["trained_on"], "mae_kmh": m["mae_kmh"],
                            "test_period": m["test_period"]} if self.model is not None
                           else {"name": "HistGB trained on METR-LA 2012"})
        self.bbox, self.lock = bbox, lock or threading.Lock()
        self.poll_s, self.chp_s = poll_s, chp_s
        self.incidents: List[Incident] = []
        self.incidents_at: Optional[pd.Timestamp] = None
        self.error: Optional[str] = None
        self._seen: set = set()
        self._thread: Optional[threading.Thread] = None

    @property
    def ready(self) -> bool:
        return self.view.T >= N_LAGS

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="pems-live", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        last_chp = 0.0
        while True:
            self.poll_sensors()
            if time.monotonic() - last_chp >= self.chp_s:
                self.poll_chp()
                last_chp = time.monotonic()
            time.sleep(self.poll_s)

    def poll_sensors(self) -> None:
        try:
            for name in live_files():
                if name in self._seen:
                    continue
                ts, readings = parse_5minagg(fetch(LIVE_DIR + name).decode())
                with self.lock:
                    self.view.add(ts, readings)
                self._seen.add(name)
            self.error = None
        except Exception as err:  # offline or feed down: the live mode reports it, the replay is unaffected
            self.error = f"PeMS: {err}"

    def poll_chp(self) -> None:
        try:
            found = parse_chp_kml(fetch(CHP_KML).decode("utf-8", "replace"), self.bbox)
            with self.lock:
                self.incidents, self.incidents_at = found, now_la()
        except Exception as err:
            self.error = f"CHP: {err}"

    def status(self) -> dict:
        v = self.view
        return {"available": self.ready, "updated": None if not v.T else f"{v.index[-1]:%a %H:%M}", "samples": v.T - v.padded,
                "sensors": v.S, **v.counts(), "chp_incidents": len(self.incidents), "error": self.error,
                "model": self.model_info,
                "source": "Caltrans PeMS District 7 live feed · CHP incidents via Caltrans QuickMap"}


def now_la() -> pd.Timestamp:
    """Local time of Los Angeles (the feeds' clock), naive like the data."""
    return pd.Timestamp.now(tz="America/Los_Angeles").tz_localize(None)
