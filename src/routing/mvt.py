"""Minimal Mapbox Vector Tile reader (protobuf wire format), enough for building and road layers."""

from __future__ import annotations

from typing import Dict, Iterator, List, Tuple


def _varint(buf: bytes, i: int) -> Tuple[int, int]:
    shift = out = 0
    while True:
        b = buf[i]
        i += 1
        out |= (b & 0x7F) << shift
        if not b & 0x80:
            return out, i
        shift += 7


def _fields(buf: bytes) -> Iterator[Tuple[int, int, object]]:
    i = 0
    while i < len(buf):
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            val, i = _varint(buf, i)
        elif wire == 2:
            n, i = _varint(buf, i)
            val, i = buf[i:i + n], i + n
        elif wire == 1:
            val, i = buf[i:i + 8], i + 8
        elif wire == 5:
            val, i = buf[i:i + 4], i + 4
        else:
            raise ValueError("unsupported wire type")
        yield field, wire, val


def _packed(buf: bytes) -> List[int]:
    out, i = [], 0
    while i < len(buf):
        v, i = _varint(buf, i)
        out.append(v)
    return out


def _value(buf: bytes):
    import struct
    for field, _, v in _fields(buf):
        if field == 1:
            return v.decode()
        if field == 2:
            return struct.unpack("<f", v)[0]
        if field == 3:
            return struct.unpack("<d", v)[0]
        if field in (4, 5):
            return v
        if field == 6:
            return (v >> 1) ^ -(v & 1)
        if field == 7:
            return bool(v)
    return None


def _geometry(cmds: List[int]) -> List[List[Tuple[int, int]]]:
    parts: List[List[Tuple[int, int]]] = []
    x = y = i = 0
    while i < len(cmds):
        cid, count = cmds[i] & 7, cmds[i] >> 3
        i += 1
        for _ in range(count):
            if cid == 7:
                if parts and parts[-1]:
                    parts[-1].append(parts[-1][0])
                continue
            dx, dy = cmds[i], cmds[i + 1]
            i += 2
            x += (dx >> 1) ^ -(dx & 1)
            y += (dy >> 1) ^ -(dy & 1)
            if cid == 1:
                parts.append([])
            parts[-1].append((x, y))
    return parts


def decode(tile: bytes) -> Dict[str, dict]:
    """{layer: {"extent": int, "features": [{"type": 1|2|3, "properties": {...}, "parts": [[(x, y)...]]}]}}; y grows downwards."""
    out: Dict[str, dict] = {}
    for field, _, raw in _fields(tile):
        if field != 3:
            continue
        name, keys, values, feats, extent = "", [], [], [], 4096
        for f, _, v in _fields(raw):
            if f == 1:
                name = v.decode()
            elif f == 2:
                feats.append(v)
            elif f == 3:
                keys.append(v.decode())
            elif f == 4:
                values.append(_value(v))
            elif f == 5:
                extent = v
        features = []
        for fb in feats:
            tags: List[int] = []
            gtype, geom = 0, []
            for f, _, v in _fields(fb):
                if f == 2:
                    tags = _packed(v)
                elif f == 3:
                    gtype = v
                elif f == 4:
                    geom = _packed(v)
            props = {keys[k]: values[v] for k, v in zip(tags[::2], tags[1::2])}
            features.append({"type": gtype, "properties": props, "parts": _geometry(geom)})
        out[name] = {"extent": extent, "features": features}
    return out
