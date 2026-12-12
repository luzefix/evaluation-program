"""Reader for Gatan DigitalMicrograph files (.dm3 / .dm4), numpy only.

A DM file is a tree of tags (groups and typed values). The images are in
``ImageList``; every image has ``ImageData`` (data array, dimensions, calibrations)
and ``ImageTags`` (microscope, DigiScan, EDS / EELS settings, ...). The first image
is usually a small RGB thumbnail of the display and is skipped.

Large arrays are not read while the tag tree is parsed: their position in the file
is remembered and :meth:`DMImage.data` reads them on first use, so opening a file
with a 4096² image or a spectrum image only costs the tag tree.

Format description: C. Boothroyd, "DM3 / DM4 file format" (as also used by
RosettaSciIO and ncempy).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# tag value types: code -> struct format (sizes are the same in DM3 and DM4)
_SIMPLE = {2: "h", 3: "i", 4: "H", 5: "I", 6: "f", 7: "d", 8: "?", 9: "b", 10: "B", 11: "q", 12: "Q"}
_STRUCT, _STRING, _ARRAY = 15, 18, 20
_SMALL_ARRAY = 256          # arrays up to this length are read while parsing (strings, small vectors)

# ImageData DataType -> numpy dtype (little endian; byte order of the file is applied on reading)
DATA_TYPES = {1: "i2", 2: "f4", 3: "c8", 6: "u1", 7: "i4", 8: "u4", 9: "i1", 10: "u2", 11: "u4",
              12: "f8", 13: "c16", 14: "u1", 23: "u4", 39: "i8", 40: "u8"}
RGB_TYPES = (8, 23)

# length units -> factor to nm
LENGTH_TO_NM = {"nm": 1.0, "µm": 1e3, "um": 1e3, "μm": 1e3, "mm": 1e6, "m": 1e9, "Å": 0.1, "A": 0.1,
                "pm": 1e-3}
# reciprocal length units -> factor to 1/nm
RECIPROCAL_TO_NM = {"1/nm": 1.0, "nm-1": 1.0, "1/µm": 1e-3, "1/um": 1e-3, "1/Å": 10.0, "1/A": 10.0,
                    "1/pm": 1e3}


@dataclass
class ArrayRef:
    """A large array in the file: element type code, length, file offset."""
    etype: int
    length: int
    offset: int


@dataclass
class Axis:
    size: int
    scale: float = 1.0
    offset: float = 0.0          # physical value of index 0
    units: str = ""

    def values(self) -> np.ndarray:
        return self.offset + self.scale * np.arange(self.size)

    @property
    def is_length(self) -> bool:
        return self.units in LENGTH_TO_NM

    @property
    def scale_nm(self) -> float | None:
        """Scale in nm (None if the axis is not a length)."""
        f = LENGTH_TO_NM.get(self.units)
        return None if f is None else self.scale * f


@dataclass
class DMImage:
    path: Path
    index: int                   # position in ImageList
    name: str
    dtype: np.dtype
    shape: tuple                 # numpy shape: (ny, nx), (n,), (nE, ny, nx) ...
    axes: list                   # Axis per numpy dimension (same order as shape)
    tags: dict                   # ImageTags
    _ref: ArrayRef | None = None
    _big_endian: bool = False
    _data: np.ndarray | None = field(default=None, repr=False)

    # --------------------------------------------------------------- data
    @property
    def data(self) -> np.ndarray:
        if self._data is None:
            self._data = self._read()
        return self._data

    def _read(self) -> np.ndarray:
        if self._ref is None:
            raise ValueError(f"image {self.name!r} has no data array")
        dt = self.dtype.newbyteorder(">" if self._big_endian else "<")
        n = int(np.prod(self.shape))
        with open(self.path, "rb") as f:
            f.seek(self._ref.offset)
            raw = f.read(n * dt.itemsize)
        if len(raw) < n * dt.itemsize:
            raise ValueError(f"{self.path.name}: file is truncated (image {self.name!r})")
        return np.frombuffer(raw, dt).reshape(self.shape).astype(dt.newbyteorder("="))

    # --------------------------------------------------------------- description
    @property
    def kind(self) -> str:
        """'image', 'spectrum', 'spectrum image', 'diffraction' or 'other'."""
        nd = len(self.shape)
        units = [a.units for a in self.axes]
        if nd == 1:
            return "spectrum"
        if nd == 2 and all(u in RECIPROCAL_TO_NM for u in units):
            return "diffraction"
        if nd == 2:
            return "image"
        if nd == 3 and self.axes[0].units in ("eV", "keV"):
            return "spectrum image"
        return "other"

    @property
    def signal(self) -> str:
        """Signal type: 'EELS', 'X-ray' (EDS), 'DigiScan' (STEM detector), 'CCD' ..."""
        md = self.tags.get("Meta Data", {})
        if isinstance(md, dict) and md.get("Signal"):
            return str(md["Signal"])
        if isinstance(self.tags.get("DigiScan"), dict):
            return "STEM"
        return ""

    @property
    def detector(self) -> str:
        db = self.tags.get("DataBar", {})
        return str(db.get("Signal Name", "")) if isinstance(db, dict) else ""

    @property
    def pixel_nm(self) -> float | None:
        """Pixel size in nm of an image (None if not calibrated in length units)."""
        if len(self.shape) < 2:
            return None
        return self.axes[-1].scale_nm

    def microscope(self) -> dict:
        """The commonly needed acquisition parameters (missing ones are left out)."""
        mi = self.tags.get("Microscope Info", {}) or {}
        db = self.tags.get("DataBar", {}) or {}
        si = self.tags.get("Session Info", {}) or {}
        out = {}
        if mi.get("Voltage"):
            out["High tension (kV)"] = float(mi["Voltage"]) / 1e3
        if mi.get("Indicated Magnification"):
            out["Magnification"] = float(mi["Indicated Magnification"])
        for k_in, k_out in (("Operation Mode", "Mode"), ("Imaging Mode", "Imaging mode"),
                            ("Illumination Mode", "Illumination")):
            if mi.get(k_in):
                out[k_out] = str(mi[k_in])
        if mi.get("STEM Camera Length"):
            out["Camera length (mm)"] = float(mi["STEM Camera Length"])
        vendor = (mi.get("Type") or {}).get("Vendor") if isinstance(mi.get("Type"), dict) else None
        name = mi.get("Name") or mi.get("Microscope") or si.get("Microscope")
        if name or vendor:
            out["Microscope"] = " ".join(str(x) for x in (vendor, name) if x)
        if self.detector:
            out["Detector"] = self.detector
        if db.get("Acquisition Date"):
            out["Date"] = f"{db.get('Acquisition Date')} {db.get('Acquisition Time', '')}".strip()
        stage = mi.get("Stage Position")
        if isinstance(stage, dict):
            for k in ("Stage Alpha", "Stage Beta"):
                if k in stage:
                    out[k.replace("Stage ", "Tilt ") + " (°)"] = float(stage[k])
        if si.get("Specimen"):
            out["Specimen"] = str(si["Specimen"])
        if si.get("Operator"):
            out["Operator"] = str(si["Operator"])
        ds = self.tags.get("DigiScan")
        if isinstance(ds, dict) and ds.get("Sample Time"):
            out["Dwell time (µs)"] = float(ds["Sample Time"])
        return out

    def label(self) -> str:
        dims = "×".join(str(s) for s in self.shape[::-1])
        extra = f", {self.detector}" if self.detector else (f", {self.signal}" if self.signal else "")
        return f"{self.name or 'image'} [{dims}{extra}]"


@dataclass
class DMFile:
    path: Path
    version: int
    images: list           # DMImage, thumbnails left out
    tags: dict             # whole tag tree (large arrays as ArrayRef)

    def main_image(self) -> DMImage:
        """The image a user means by 'this file': the largest 2D image with a length
        calibration, else the largest data set."""
        def size(im):
            return int(np.prod(im.shape))
        imgs = [im for im in self.images if im.kind == "image" and im.pixel_nm]
        pool = imgs or self.images
        if not pool:
            raise ValueError(f"{self.path.name}: no image data found")
        # a spectrum image counts before its survey image
        si = [im for im in self.images if im.kind == "spectrum image"]
        if si and not imgs:
            return si[0]
        return max(pool, key=size)


# ------------------------------------------------------------------ tag tree parser
class _Parser:
    def __init__(self, f, version: int, big_endian: bool):
        self.f = f
        self.v4 = version == 4
        self.end = ">" if big_endian else "<"
        self.int = ">Q" if self.v4 else ">I"
        self.isize = 8 if self.v4 else 4

    def _n(self) -> int:
        return struct.unpack(self.int, self.f.read(self.isize))[0]

    def group(self) -> dict:
        f = self.f
        f.read(2)                                   # sorted, open
        n = self._n()
        out = {}
        for i in range(n):
            t = f.read(1)
            if not t:
                break
            t = t[0]
            ln = struct.unpack(">H", f.read(2))[0]
            name = f.read(ln).decode("latin-1") if ln else f"[{i}]"
            if self.v4:
                f.read(8)                           # total size of the tag (not needed)
            if t == 20:
                out[name] = self.group()
            elif t == 21:
                out[name] = self.data()
            elif t == 0:
                break
            else:
                raise ValueError(f"corrupt tag tree (tag type {t} at {f.tell()})")
        return out

    def data(self):
        f = self.f
        if f.read(4) != b"%%%%":
            raise ValueError(f"corrupt tag data at {f.tell() - 4}")
        ninfo = self._n()
        info = [self._n() for _ in range(ninfo)]
        return self._value(info)

    def _read_simple(self, t):
        c = _SIMPLE[t]
        return struct.unpack(self.end + c, self.f.read(struct.calcsize(c)))[0]

    def _value(self, info):
        t = info[0]
        if t in _SIMPLE:
            return self._read_simple(t)
        if t == _STRING:
            n = info[1]
            return self.f.read(n).decode("latin-1", "replace")
        if t == _STRUCT:
            nf = info[2]
            types = [info[4 + 2 * k] for k in range(nf)]
            return tuple(self._read_simple(tt) for tt in types)
        if t == _ARRAY:
            et = info[1]
            if et == _STRUCT:
                nf = info[3]
                types = [info[5 + 2 * k] for k in range(nf)]
                length = info[4 + 2 * nf]
                size = sum(struct.calcsize(_SIMPLE[tt]) for tt in types)
                start = self.f.tell()
                if length <= _SMALL_ARRAY:
                    vals = [tuple(self._read_simple(tt) for tt in types) for _ in range(length)]
                    return vals
                self.f.seek(start + size * length)
                return ArrayRef(et, length, start)
            length = info[2]
            c = _SIMPLE[et]
            isz = struct.calcsize(c)
            start = self.f.tell()
            if length <= _SMALL_ARRAY:
                raw = self.f.read(isz * length)
                if et == 4:                         # ushort arrays are UTF-16 strings
                    try:
                        return raw.decode("utf-16-le" if self.end == "<" else "utf-16-be").rstrip("\x00")
                    except UnicodeDecodeError:
                        pass
                return list(struct.unpack(self.end + c * length, raw))
            self.f.seek(start + isz * length)
            return ArrayRef(et, length, start)
        raise ValueError(f"unknown tag data type {t}")


def read_tags(path) -> tuple[int, bool, dict]:
    """(version, big_endian, tag tree) of a DM3 / DM4 file."""
    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(4)
        if len(head) < 4:
            raise ValueError(f"{path.name}: not a DigitalMicrograph file (too short)")
        version = struct.unpack(">i", head)[0]
        if version not in (3, 4):
            raise ValueError(f"{path.name}: not a DigitalMicrograph 3/4 file (version field {version})")
        f.read(8 if version == 4 else 4)            # root length
        byteorder = struct.unpack(">i", f.read(4))[0]
        big = byteorder == 0
        tags = _Parser(f, version, big).group()
    return version, big, tags


def _axes(calibs: dict, dims: list) -> list:
    """Axis per DM dimension (DM order: x first)."""
    out = []
    cal = list(calibs.values()) if isinstance(calibs, dict) else []
    for i, n in enumerate(dims):
        c = cal[i] if i < len(cal) and isinstance(cal[i], dict) else {}
        scale = float(c.get("Scale", 1.0) or 1.0)
        origin = float(c.get("Origin", 0.0) or 0.0)
        units = c.get("Units", "")
        units = units if isinstance(units, str) else ""
        out.append(Axis(int(n), scale, -origin * scale, units.strip()))
    return out


def load_dm(path) -> DMFile:
    """Read a DM3 / DM4 file: tag tree and the images in it (data read lazily)."""
    path = Path(path)
    version, big, tags = read_tags(path)
    images = []
    il = tags.get("ImageList", {})
    for i, (key, im) in enumerate(il.items()):
        if not isinstance(im, dict):
            continue
        d = im.get("ImageData", {})
        ref = d.get("Data")
        dt_code = d.get("DataType")
        dims_t = d.get("Dimensions", {})
        dims = [int(v) for v in dims_t.values()] if isinstance(dims_t, dict) else []
        if not dims or dt_code is None:
            continue
        if dt_code in RGB_TYPES and len(il) > 1:
            continue                                # display thumbnail
        if dt_code not in DATA_TYPES:
            continue
        dtype = np.dtype(DATA_TYPES[dt_code])
        axes = _axes(d.get("Calibrations", {}).get("Dimension", {}), dims)
        shape = tuple(dims[::-1])                    # numpy: slowest dimension first
        img = DMImage(path=path, index=i, name=str(im.get("Name", "") or ""), dtype=dtype, shape=shape,
                      axes=axes[::-1], tags=im.get("ImageTags", {}) or {},
                      _ref=ref if isinstance(ref, ArrayRef) else None, _big_endian=big)
        if img._ref is None and isinstance(ref, list):       # tiny image read with the tags
            img._data = np.asarray(ref, dtype).reshape(shape)
        elif img._ref is None:
            continue
        images.append(img)
    if not images:
        raise ValueError(f"{path.name}: no image data in the file")
    return DMFile(path, version, images, tags)
