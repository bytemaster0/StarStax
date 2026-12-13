"""Minimal, dependency-free FITS reader/writer.

Handles what the Seestar S50 produces (16-bit Bayer lights, 16-bit RGB stacks)
plus 32-bit float images written by StarStax itself.  Files are only ever opened
for reading unless :func:`write_fits` is called with an explicit output path.
"""
from __future__ import annotations

import os
import numpy as np

BLOCK = 2880
_DTYPES = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}


def _parse_value(raw: str):
    raw = raw.strip()
    if not raw:
        return None
    if raw.startswith("'"):
        # string: up to closing quote ('' is an escaped quote)
        out, i = [], 1
        while i < len(raw):
            c = raw[i]
            if c == "'":
                if i + 1 < len(raw) and raw[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                break
            out.append(c)
            i += 1
        return "".join(out).rstrip()
    val = raw.split("/", 1)[0].strip()
    if val == "T":
        return True
    if val == "F":
        return False
    try:
        if any(ch in val for ch in ".EeDd"):
            return float(val.replace("D", "E").replace("d", "e"))
        return int(val)
    except ValueError:
        return val


def read_header(path: str) -> tuple[dict, int]:
    """Return (header dict, byte offset of data)."""
    header: dict = {}
    with open(path, "rb") as fh:
        offset = 0
        done = False
        while not done:
            block = fh.read(BLOCK)
            if len(block) < BLOCK:
                raise ValueError(f"Truncated FITS header: {path}")
            offset += BLOCK
            for i in range(0, BLOCK, 80):
                card = block[i:i + 80].decode("ascii", errors="replace")
                key = card[:8].strip()
                if key == "END":
                    done = True
                    break
                if card[8:10] == "= ":
                    header[key] = _parse_value(card[10:])
    return header, offset


def read_fits(path: str) -> tuple[np.ndarray, dict]:
    """Read the primary HDU.

    Returns ``(data, header)``.  Integer data is returned in its natural
    unsigned/signed form after applying BZERO/BSCALE (uint16 for Seestar
    files).  3-axis images are returned as (H, W, C).
    Row order is kept as stored in the file (Seestar writes top-down).
    """
    header, offset = read_header(path)
    bitpix = int(header["BITPIX"])
    naxis = int(header.get("NAXIS", 0))
    shape = [int(header[f"NAXIS{i}"]) for i in range(naxis, 0, -1)]
    count = int(np.prod(shape))
    dt = np.dtype(_DTYPES[bitpix])
    with open(path, "rb") as fh:
        fh.seek(offset)
        buf = fh.read(count * dt.itemsize)
    data = np.frombuffer(buf, dtype=dt, count=count).reshape(shape)
    bzero = header.get("BZERO", 0) or 0
    bscale = header.get("BSCALE", 1) or 1
    if bitpix == 16 and bzero == 32768 and bscale == 1:
        data = (data.view(">u2") ^ 0x8000).astype(np.uint16)  # fast signed->unsigned
    elif bitpix == 8 and bzero == 0 and bscale == 1:
        data = data.astype(np.uint8)
    elif bzero != 0 or bscale != 1:
        data = data.astype(np.float32) * np.float32(bscale) + np.float32(bzero)
    else:
        data = data.astype(data.dtype.newbyteorder("="))
    if naxis == 3:
        data = np.ascontiguousarray(np.moveaxis(data, 0, -1))
    return data, header


def _card(key: str, value, comment: str = "") -> str:
    if isinstance(value, bool):
        v = f"{'T' if value else 'F':>20}"
    elif isinstance(value, (int, np.integer)):
        v = f"{int(value):>20d}"
    elif isinstance(value, (float, np.floating)):
        v = f"{float(value):>20.10G}"
    else:
        s = str(value).replace("'", "''")
        v = f"'{s:<8}'"
    card = f"{key:<8}= {v}"
    if comment:
        card += f" / {comment}"
    return card[:80].ljust(80)


def write_fits(path: str, data: np.ndarray, extra: dict | None = None) -> None:
    """Write a float32 FITS image (H, W) or (H, W, C)."""
    data = np.asarray(data, dtype=np.float32)
    if data.ndim == 3:
        planes = np.moveaxis(data, -1, 0)
        dims = [data.shape[1], data.shape[0], data.shape[2]]
    else:
        planes = data
        dims = [data.shape[1], data.shape[0]]
    cards = [_card("SIMPLE", True, "conforms to FITS standard"),
             _card("BITPIX", -32, "32-bit float"),
             _card("NAXIS", len(dims))]
    for i, d in enumerate(dims, 1):
        cards.append(_card(f"NAXIS{i}", d))
    cards.append(_card("ROWORDER", "TOP-DOWN", "row order of the image"))
    cards.append(_card("CREATOR", "StarStax"))
    for k, v in (extra or {}).items():
        if v is None or k in ("SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2",
                              "NAXIS3", "BZERO", "BSCALE", "EXTEND", "END"):
            continue
        cards.append(_card(k[:8].upper(), v))
    cards.append("END".ljust(80))
    hdr = "".join(cards).encode("ascii", errors="replace")
    hdr += b" " * ((-len(hdr)) % BLOCK)
    body = np.ascontiguousarray(planes).astype(">f4").tobytes()
    body += b"\0" * ((-len(body)) % BLOCK)
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        fh.write(hdr)
        fh.write(body)
    os.replace(tmp, path)
