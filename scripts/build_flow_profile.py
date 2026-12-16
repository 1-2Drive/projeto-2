"""Real traffic flow (vehicles per hour) and lane count at every METR-LA sensor, from Caltrans PeMS District 7.

METR-LA has speeds only, so the 3D drive used to guess how many cars to show. LargeST (Liu et al., NeurIPS 2023)
publishes the PeMS flow of 8,600 California detectors, 2017-2021, with each station's lane count; the METR-LA
sensors are PeMS stations, so 201 of the 207 are in it under the same ID. The flow of the same months as METR-LA
(March-June) of 2019 is read here and reduced to a typical week: the median flow of each station for every
weekday and 5-minute slot. The 3D drive combines it with the speed METR-LA measured at that moment
(density = flow / speed). The six stations missing from LargeST take the flow of their closest neighbour in the
METR-LA sensor graph (flagged as imputed).

The 2019 file is 7 GB, stored time x station; only whole weeks are read, with HTTP range requests.

Run once: PYTHONPATH=. python scripts/build_flow_profile.py
"""

from __future__ import annotations

import io
import pickle
import urllib.request
import warnings
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

BASE = "https://huggingface.co/datasets/ttydsc30/TrafficForecast-LargeST-Project-Dataset/resolve/main/data/raw/"
YEAR = 2019
WEEKS = pd.date_range(f"{YEAR}-03-04", f"{YEAR}-06-24", freq="7D")  # Mondays, the months METR-LA covers
ADJ = Path("data/raw/traffic/adj_mx.pkl")
OUT = Path("data/processed/metr_la_flow_profile.npz")
SLOTS = 288


class RangeFile(io.RawIOBase):
    """A read-only remote file: each read is one HTTP range request (h5py reads the header in small pieces)."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def main() -> None:
    ids, _, adj = pickle.load(open(ADJ, "rb"), encoding="latin1")
    ids = [str(i) for i in ids]
    meta = pd.read_csv(BASE + "metadata.csv").set_index("ID")
    meta.index = meta.index.astype(str)
    h = h5py.File(io.BufferedReader(RangeFile(f"{BASE}{YEAR}.h5"), buffer_size=4 * 2**20), "r")
    t = pd.to_datetime(h["t/axis1"][:])
    items = h["t/block0_items"][:].astype(str)
    have = [i for i in ids if i in set(items)]
    col = {s: k for k, s in enumerate(items)}
    cols = np.array([col[i] for i in have])
    weeks = []
    for start in WEEKS:
        i0 = int(np.searchsorted(t, start))
        weeks.append(h["t/block0_values"][i0 : i0 + 7 * SLOTS][:, cols])  # whole rows: the file is time x station
        print(f"{start:%Y-%m-%d}: read", flush=True)
    per5 = np.stack(weeks)  # weeks x (7*288) x stations, vehicles per 5 minutes (all lanes)
    per5[per5 <= 0] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a station down in every week: filled below
        typical = np.nanmedian(per5, axis=0).reshape(7, SLOTS, len(have)) * 12  # veh/h, Monday first
    flow = np.full((len(ids), 7, SLOTS), np.nan, dtype=np.float32)
    lanes = np.zeros(len(ids), dtype=np.int8)
    for k, s in enumerate(have):
        flow[ids.index(s)] = typical[:, :, k]
        lanes[ids.index(s)] = int(meta.loc[s, "Lanes"])
    imputed = np.isnan(flow).all(axis=(1, 2))
    for i in np.where(imputed)[0]:
        w = np.where(imputed, 0, np.maximum(adj[i], adj[:, i]))
        w[i] = 0
        j = int(np.argmax(w))
        flow[i], lanes[i] = flow[j], lanes[j]
        print(f"sensor {ids[i]} not in LargeST: uses {ids[j]}")
    # Rare empty slots (detector down every week) take the station's neighbouring slots.
    for i in range(len(ids)):
        f = pd.DataFrame(flow[i].T).interpolate(limit_direction="both").to_numpy().T
        flow[i] = f
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, ids=np.array(ids), flow_vph=flow.astype(np.float32), lanes=lanes, imputed=imputed,
                        source=np.array(f"Caltrans PeMS D7 via LargeST, {WEEKS[0]:%b}-{WEEKS[-1]:%b} {YEAR}, "
                                        f"median of {len(WEEKS)} weeks"))
    per_lane = flow / np.maximum(lanes, 1)[:, None, None]
    print(f"{OUT}: {len(ids)} sensors ({imputed.sum()} imputed), veh/h/lane p50 {np.nanmedian(per_lane):.0f} "
          f"p95 {np.nanpercentile(per_lane, 95):.0f}")


if __name__ == "__main__":
    main()
