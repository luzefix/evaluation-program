"""elabFTW synchronisation: synthesis parameters -> local sample database.

Configuration (never stored in the repository)::

    ~/.evaluation_program/elabftw.json
    {
      "url": "https://elab.example.org",          # instance, without /api/v2
      "api_key": "3-abc...",                       # read-only key is enough
      "verify_ssl": true,
      "entities": ["experiments"],                 # and/or "items"
      "categories": ["Thin Film Growth"]           # empty list = all categories
    }

The API key can also be given in the environment variable ``ELABFTW_API_KEY``.

The official client ``elabapi-python`` is used when installed
(``pip install elabapi-python``); otherwise plain HTTPS requests to the same
REST API v2 endpoints are made.

Run ``python -m evalprog.db.elab`` for a sync from the command line (e.g. from
the Windows Task Scheduler); the GUI checks once a day on its own.
"""

from __future__ import annotations

import html
import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

from evalprog.materials import USER_DIR

from .naming import guess_sample
from .store import Database, get_db

CONFIG_PATH = USER_DIR / "elabftw.json"
SOURCE = "elabFTW"
SYNC_INTERVAL = timedelta(days=1)
# bump when parse_body reads entries differently: the next sync then re-reads every entry
PARSER_VERSION = "2"   # 2: temperature blocks of heterostructures get the layer prefix (L2 T_Dep, ...)


# ----------------------------------------------------------------- config
ALT_CONFIG_PATH = Path(os.environ.get("APPDATA", Path.home())) / "evalprog" / "elabftw.json"


def config_path() -> Path:
    """~/.evaluation_program/elabftw.json, or %APPDATA%/evalprog/elabftw.json if only that exists."""
    if not CONFIG_PATH.is_file() and ALT_CONFIG_PATH.is_file():
        return ALT_CONFIG_PATH
    return CONFIG_PATH


def load_config(path: Path | None = None) -> dict:
    p = Path(path) if path else config_path()
    cfg = {"url": "", "api_key": "", "verify_ssl": True, "entities": ["experiments"],
           "categories": ["Thin Film Growth"], "auto_sync": True}
    if p.is_file():
        cfg.update(json.loads(p.read_text(encoding="utf-8")))
    if os.environ.get("ELABFTW_API_KEY"):
        cfg["api_key"] = os.environ["ELABFTW_API_KEY"]
    cfg["url"] = cfg["url"].strip().rstrip("/")
    if cfg["url"].startswith("http://") and not cfg.get("allow_http"):
        # a redirect http -> https drops the Authorization header (login page instead of JSON)
        cfg["url"] = "https://" + cfg["url"][7:]
    if cfg["url"].endswith("/api/v2"):
        cfg["url"] = cfg["url"][:-7]
    return cfg


def save_config(cfg: dict, path: Path | None = None):
    p = Path(path) if path else config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    try:
        os.chmod(p, 0o600)
    except OSError:
        pass


def is_configured(cfg: dict | None = None) -> bool:
    cfg = cfg or load_config()
    return bool(cfg.get("url") and cfg.get("api_key"))


# ----------------------------------------------------------------- client
class Client:
    """Minimal read-only access to /api/v2/{experiments,items}."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base = cfg["url"] + "/api/v2"
        self._api = None
        try:
            import elabapi_python as ea   # official client
            conf = ea.Configuration()
            conf.host = self.base
            conf.api_key["api_key"] = cfg["api_key"]
            conf.api_key_prefix["api_key"] = ""
            conf.verify_ssl = bool(cfg.get("verify_ssl", True))
            client = ea.ApiClient(conf)
            client.set_default_header("Authorization", cfg["api_key"])
            self._api = {"experiments": ea.ExperimentsApi(client), "items": ea.ItemsApi(client)}
        except ImportError:
            pass

    def _get(self, path: str, **params):
        url = f"{self.base}/{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        req = urllib.request.Request(url, headers={"Authorization": self.cfg["api_key"],
                                                   "Accept": "application/json"})
        ctx = None
        if url.startswith("https") and not self.cfg.get("verify_ssl", True):
            ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(req, timeout=60, context=ctx) as r:
            data = r.read().decode("utf-8")
            if "json" not in (r.headers.get("Content-Type") or ""):
                raise RuntimeError(f"elabFTW answered with {r.headers.get('Content-Type')} from {r.geturl()} "
                                   "instead of JSON: check the URL (https) and the API key")
            return json.loads(data)

    def entity(self, kind: str, eid: int) -> dict:
        """One full entity (the list endpoint leaves out the body)."""
        if self._api is not None:
            fn = (self._api[kind].get_experiment if kind == "experiments" else self._api[kind].get_item)
            e = fn(int(eid))
            return e.to_dict() if hasattr(e, "to_dict") else dict(e)
        return self._get(f"{kind}/{int(eid)}")

    def entities(self, kind: str, page: int = 100):
        """All entities of ``kind`` ('experiments' or 'items') as dicts."""
        offset = 0
        while True:
            if self._api is not None:
                fn = (self._api[kind].read_experiments if kind == "experiments" else self._api[kind].read_items)
                batch = [e.to_dict() if hasattr(e, "to_dict") else dict(e) for e in fn(limit=page, offset=offset)]
            else:
                batch = self._get(kind, limit=page, offset=offset)
            yield from batch
            if len(batch) < page:
                return
            offset += page

    # ------------------------------------------------------------- writing
    def _request(self, method: str, path: str, data: bytes | None = None, content_type: str | None = None):
        """Write request (POST/PATCH) with plain urllib; returns (status, headers, body)."""
        url = f"{self.base}/{path}"
        headers = {"Authorization": self.cfg["api_key"], "Accept": "application/json"}
        if content_type:
            headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        ctx = None
        if url.startswith("https") and not self.cfg.get("verify_ssl", True):
            ctx = ssl._create_unverified_context()
        try:
            with urllib.request.urlopen(req, timeout=120, context=ctx) as r:
                return r.status, dict(r.headers), r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            msg = e.read().decode("utf-8", "replace")[:300]
            if e.code in (401, 403):
                raise PermissionError(f"elabFTW refused the change ({e.code}). Either the API key is "
                                      f"read-only (create a 'Read/Write' key in elabFTW) or you may not edit "
                                      f"this entry (e.g. it belongs to someone else). {msg}") from None
            raise RuntimeError(f"elabFTW error {e.code}: {msg}") from None

    def upload(self, kind: str, eid: int, path, comment: str = "", name: str = "") -> dict:
        """Attach a file to an entry (as ``name`` if given); returns the upload record (id, long_name, storage, ...)."""
        p = Path(path)
        # the lab book is for visualisation only: figures yes, data files no (they go to the chair drive)
        # exception: small 3D models of lamellae, which the lock-in program loads from the entry
        if p.suffix.lower() not in UPLOAD_SUFFIXES + MODEL_SUFFIXES or p.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError(f"{p.name}: only figures and lamella models (PNG/JPG/SVG/LAM3D, up to {MAX_UPLOAD_BYTES // 1024 // 1024} MB) "
                             "are uploaded to the lab book; data files belong on the chair drive.")
        boundary = "----evalprog" + os.urandom(8).hex()
        parts = []
        for key, value in (("comment", comment),):
            parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n"
                         .encode("utf-8"))
        ctype = "image/png" if p.suffix.lower() == ".png" else "application/octet-stream"
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{name or p.name}\"\r\n"
                     f"Content-Type: {ctype}\r\n\r\n".encode("utf-8") + p.read_bytes() + b"\r\n")
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        _, headers, _ = self._request("POST", f"{kind}/{int(eid)}/uploads", b"".join(parts),
                                      f"multipart/form-data; boundary={boundary}")
        loc = headers.get("Location") or headers.get("location") or ""
        uid = loc.rstrip("/").rsplit("/", 1)[-1]
        if uid.isdigit():
            return self._get(f"{kind}/{int(eid)}/uploads/{uid}")
        # older instances: take the newest upload with this name
        ups = [u for u in self._get(f"{kind}/{int(eid)}/uploads") if u.get("real_name") == (name or p.name)]
        if not ups:
            raise RuntimeError("Upload done, but the file could not be found in the entry.")
        return max(ups, key=lambda u: u.get("id", 0))

    def download(self, kind: str, eid: int, upload_id: int) -> bytes:
        """Content of an attachment."""
        url = f"{self.base}/{kind}/{int(eid)}/uploads/{int(upload_id)}?format=binary"
        req = urllib.request.Request(url, headers={"Authorization": self.cfg["api_key"]})
        ctx = None
        if url.startswith("https") and not self.cfg.get("verify_ssl", True):
            ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(req, timeout=120, context=ctx) as r:
            return r.read()

    def create_experiment(self, title: str, template=None, category=None, status=None, date=None,
                          tags=()) -> int:
        """Create a new experiment (optionally from a template) and set its fields; returns its id."""
        payload = {"template": int(template)} if template else {}
        _, headers, _ = self._request("POST", "experiments", json.dumps(payload).encode("utf-8"),
                                      "application/json")
        loc = headers.get("Location") or headers.get("location") or ""
        eid = loc.rstrip("/").rsplit("/", 1)[-1]
        if not eid.isdigit():
            raise RuntimeError("elabFTW did not return the id of the new entry.")
        eid = int(eid)
        fields = {"title": title}
        if category:
            fields["category"] = int(category)
        if status:
            fields["status"] = int(status)
        if date:
            fields["date"] = str(date)
        self._request("PATCH", f"experiments/{eid}", json.dumps(fields).encode("utf-8"), "application/json")
        for t in tags or ():
            self._request("POST", f"experiments/{eid}/tags", json.dumps({"tag": t}).encode("utf-8"),
                          "application/json")
        return eid

    def update_location(self, kind: str, eid: int, paragraph: str) -> bool:
        """Write the data location (``paragraph`` from :func:`location_html`) as the line
        'Datenablage' of the head block 'Übersicht' (LABBOOK_STYLE.md 2.1). Other lines of the block
        and the rest of the text are untouched; the old 'Data location (Evaluation Program)' paragraph
        is taken over. Returns False if nothing had to be changed."""
        from . import labbook
        inner = re.sub(r"^<p[^>]*>\s*<strong>[^<]*</strong>\s*|</p>\s*$", "", paragraph.strip())

        def change(body):
            old = labbook._OV_RE.search(body)
            new = labbook.set_overview(body, {"Datenablage": inner}, "")
            if old:                                   # keep the stamp line; refresh only on a real change
                same = labbook._text(old.group(0))
                if same == labbook._text(labbook._OV_RE.search(new).group(0)):
                    return body
            return labbook.set_overview(body, {"Datenablage": inner},
                                        f"Stand {datetime.now():%Y-%m-%d %H:%M}, {labbook.PROGRAM}")
        return change_body(self, kind, eid, change)

    def add_tags(self, kind: str, eid: int, tags) -> list:
        """Add the tags that the entry does not have yet (best effort); returns the added ones."""
        try:
            have = {t.strip().lower() for t in (self._get(f"{kind}/{int(eid)}").get("tags") or "").split("|")}
        except Exception:  # noqa: BLE001
            have = set()
        added = []
        for t in dict.fromkeys(x.strip() for x in tags or () if x and x.strip()):
            if t.lower() in have:
                continue
            try:
                self._request("POST", f"{kind}/{int(eid)}/tags", json.dumps({"tag": t}).encode("utf-8"),
                              "application/json")
                added.append(t)
            except Exception:  # noqa: BLE001
                pass
        return added

    def link_entries(self, kind: str, eid: int, target_kind: str, target_id: int) -> bool:
        """eLab link from entry ``eid`` to ``target_id`` (LABBOOK_STYLE.md 1); False if it failed."""
        path = "experiments_links" if target_kind == "experiments" else "items_links"
        try:
            self._request("POST", f"{kind}/{int(eid)}/{path}/{int(target_id)}", b"{}", "application/json")
            return True
        except Exception:  # noqa: BLE001
            return False

    def patch(self, kind: str, eid: int, fields: dict):
        """PATCH fields of an entry (e.g. {"metadata": "<json>"})."""
        self._request("PATCH", f"{kind}/{int(eid)}", json.dumps(fields).encode("utf-8"), "application/json")

    def get_json(self, path: str, **params):
        """Plain GET of an API path (users, links, ...)."""
        return self._get(path, **params)

    def append_body(self, kind: str, eid: int, html_fragment: str):
        """Append HTML to the main text of an entry (the old text is kept)."""
        change_body(self, kind, eid, lambda body: body + "\n" + html_fragment)


UPLOAD_SUFFIXES = (".png", ".jpg", ".jpeg", ".svg")
MODEL_SUFFIXES = (".lam3d",)
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
LOCATION_MARK = "Data location (Evaluation Program):"
LOCATION_RE = re.compile(r"<p[^>]*>\s*<strong>\s*Data location \(Evaluation Program\):\s*</strong>.*?</p>",
                         re.S | re.I)


def location_html(folder, overview=None, drive_path=None) -> str:
    """Paragraph for the top of an entry: where the evaluated data of the sample is stored.
    ``folder``/``overview`` are shown as given (pass UNC paths), ``drive_path`` the
    drive-letter form (optional)."""
    esc = html.escape
    txt = f"<p><strong>Datenablage:</strong> {esc(str(folder))}"
    if drive_path and str(drive_path) != str(folder):
        txt += f" &nbsp;(<code>{esc(str(drive_path))}</code>)"
    if overview:
        txt += f"<br />Serienübersicht: {esc(str(overview))}"
    return txt + "</p>"


def download_url(upload: dict) -> str:
    """Relative link to an uploaded file, as elabFTW uses it in the main text."""
    q = urllib.parse.urlencode({"name": upload.get("real_name", ""), "f": upload.get("long_name", ""),
                                "storage": upload.get("storage", 1)})
    return f"app/download.php?{q}"


def entry_link(cfg: dict, kind: str, eid: int) -> str:
    page = "experiments" if kind == "experiments" else "database"
    return f"{cfg['url']}/{page}.php?mode=view&id={int(eid)}"


def template_body(client: Client, title: str) -> str:
    """Main text of the experiment template ``title`` ('' if not found)."""
    for t in client._get("experiments_templates") or []:
        if (t.get("title") or "").strip().lower() == title.strip().lower():
            return t.get("body") or client._get(f"experiments_templates/{int(t['id'])}").get("body") or ""
    return ""


def change_body(client, kind: str, eid: int, change, tries: int = 4) -> bool:
    """Write ``change(body)`` as the text of an entry without losing what somebody else saves meanwhile:
    the text is read again right before writing; if it differs, the change is made once more on the
    new text. An entry that keeps changing is left alone (error). False if there is nothing to change."""
    path = f"{kind}/{int(eid)}"
    body = client._get(path).get("body") or ""
    for _ in range(tries):
        new = change(body)
        if new == body:
            return False
        now = client._get(path).get("body") or ""
        if now == body:
            client._request("PATCH", path, json.dumps({"body": new}).encode("utf-8"), "application/json")
            return True
        body = now
    raise RuntimeError("The entry is being changed by somebody else right now; nothing was written. "
                       "Try again in a moment.")


def append_row(cfg: dict, kind: str, eid: int, row, figure_paths=(), client: Client | None = None) -> str:
    """Upload the figure(s), then put ``row`` (a :class:`labbook.Row`) into the entry
    (LABBOOK_STYLE.md, layout per :mod:`labbook_config`):

    * thin-film sample entry and a method with a fixed place (XRD, RSM, AFM, R(T), ...): into
      that place of the template's characterisation table (added from the template if missing);
      main values also into the empty cells of the template's summary table;
    * otherwise: into the section 'Auswertung' (not collapsed), under the heading of the method and
      the optional ``row.group``.

    The row is added; only if ``row.replace`` names the Ref of a row in the entry, that one is
    replaced and kept under 'Previous evaluations'.
    ``row.placed`` tells where it went. Returns the entry link."""
    from . import labbook, labbook_config as lcfg
    client = client or Client(cfg)
    row.ref = row.replace or row.ref
    ent = client._get(f"{kind}/{int(eid)}")
    slot = lcfg.thin_film_slot(row.technique) if lcfg.is_thin_film(ent.get("category_title")) else None
    for p in figure_paths or ():
        if p:          # the figure is found again by the Ref part in its file name
            name = f"{Path(p).stem}_{labbook.ref_key(row.ref)}{Path(p).suffix}"
            row.figures.append(download_url(client.upload(kind, eid, p, comment=row.title, name=name)))

    def change(body):              # only our part (the figures are uploaded before)
        return _with_row(client, body, row, slot)
    change_body(client, kind, eid, change)
    return entry_link(cfg, kind, eid)


def _with_row(client, body: str, row, slot) -> str:
    """The text of an entry with ``row`` in its place; notes in ``row.placed`` where that is."""
    from . import labbook, labbook_config as lcfg
    if slot:
        tbody = ""
        if labbook.find_char_table(body) is None or (row.summary and labbook.summary_table(body) is None):
            try:
                tbody = template_body(client, lcfg.THIN_FILM["template"])
            except Exception:
                tbody = ""
        new = labbook.insert_thin_film(body, slot, row, labbook.characterisation_table(tbody) if tbody else None)
        if row.summary:
            new = labbook.ensure_summary_table(new, tbody)
        new, filled, left = labbook.fill_summary(new, row.summary)
        left = [x for x in left if ": the entry has " in x]
        row.placed = f"thin-film entry, place '{slot}'" + (f"; summary table: {', '.join(filled)}"
                                                            if filled else "") \
            + (f"; <b>summary table not changed, other value</b>: {'; '.join(left)}" if left else "")
    else:
        tr = labbook.row_html(row)
        new = labbook.replace_row(body, tr, row.ref) if row.replace else None
        row.placed = f"{row.section}, row replaced"
        if new is None:
            new = labbook.add_evaluation(body, row.section, tr, row.group)
            row.placed = " › ".join(x for x in (labbook.EVALUATION, row.section, row.group) if x)
    return new


# ------------------------------------------------------------ HTML tables
class _Tables(HTMLParser):
    """Collect tables as lists of rows of cell texts. Link texts lose their
    category prefix ('Chemicals - DMF' -> 'DMF'); <sub>x</sub> becomes '_x'."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._row, self._cell, self._in_a, self._a = [], None, None, False, ""

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            self._cell = []
        elif tag == "a" and self._cell is not None:
            self._in_a, self._a = True, ""
        elif tag == "sub" and self._cell is not None:
            self._cell.append("_")
        elif tag == "sup" and self._cell is not None:
            self._cell.append("^")
        elif tag in ("p", "br") and self._cell:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if tag == "a" and self._in_a:
            self._in_a = False
            t = self._a.strip()
            self._cell.append(t.split(" - ", 1)[1] if " - " in t else t)
        elif tag in ("td", "th") and self._cell is not None:
            self._row.append(_clean("".join(self._cell)))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            self.tables[-1].append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._in_a:
            self._a += data
        elif self._cell is not None:
            self._cell.append(data)


def _clean(t: str) -> str:
    t = html.unescape(t).replace("\xa0", " ").replace("​", "")
    t = re.sub(r"\$_?\{?([^$}]*)\}?\$", r"\1", t)       # LaTeX CaIrO$_3$ -> CaIrO3
    t = re.sub(r"_\s+", "_", t)
    return re.sub(r"\s+", " ", t).strip()


def _num(s: str):
    s = (s or "").strip().replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


RE_PREC = re.compile(r"^(Prec\d+)\s*:\s*(.*?)\s*\bm\s*:\s*(.*?)\s*mg$", re.I)
RE_DEP = re.compile(r"^Dep\s*:\s*([\d.,]*)\s*[µμu]?l\s*in\s*([\d.,]*)\s*sps", re.I)
RE_SOL = re.compile(r"^([\d.,]*)\s*ml\s+(.+)$", re.I)
RE_EQ = re.compile(r"^(.+?)\s*=\s*([-+]?[\d.,]*)\s*(.*)$")
RE_KV = re.compile(r"^([^:]{1,40}?)\s*:\s*(.*)$")


def _without_exports(body: str) -> str:
    """Body without the table rows written by the analysis and lock-in programs (they carry a
    'Ref: ...'): their results and settings are not growth parameters of the sample."""
    if "Ref: " not in body and "Ref (earlier): " not in body:
        return body
    from . import labbook
    cut = [(rs, re_) for s, e, depth in labbook._pairs(body, "table") if depth == 0
           for rs, re_ in labbook._top_rows(body, s, e) if re.search(r"Ref(?: \(earlier\))?: ", body[rs:re_])]
    for a, b in sorted(cut, reverse=True):
        body = body[:a] + body[b:]
    return body


def parse_body(body: str) -> tuple[dict, dict]:
    """Parameters (and units) from the body of a 'Thin Film Growth' entry.

    Layer rows (those with a *Material* cell) are numbered: the first layer gives
    plain keys (``Material``, ``Prec1``, ``Prec1 m``, ``Dep volume``, ...), further
    layers are prefixed ``L2``, ``L3``; the capping layer ``cap``. Empty cells
    are skipped. A 'Parameter | ... / Results | ...' table gives ``result: <name>``.
    Rows exported by the programs are left out.
    """
    p = _Tables()
    p.feed(_without_exports(body or ""))
    params, units = {}, {}

    def put(k, v, unit=""):
        if v is None or v == "":
            return
        params[k] = v
        if unit:
            units[k] = unit.strip()

    prefixes = iter(row_prefixes([t for t in p.tables if not (t and t[0] and t[0][0].lower() == "parameter" and len(t) > 1)]))
    for table in p.tables:
        if table and table[0] and table[0][0].lower() == "parameter" and len(table) > 1:
            head = table[0][1:]
            for row in table[1:]:
                for h, v in zip(head, row[1:]):
                    m = re.match(r"^(.*?)\s+in\s+(.*)$", h)
                    name, unit = (m.group(1), m.group(2)) if m else (h, "")
                    n = _num(v)
                    put(f"result: {name}", n if n is not None else v, unit)
            continue
        for row in table:
            if not row:
                continue
            first = row[0]
            pre = next(prefixes)
            plain = []
            for c in row[1:]:
                if not c:
                    continue
                if m := RE_PREC.match(c):
                    put(pre + m.group(1), m.group(2))
                    nums = re.findall(r"\d+(?:[.,]\d+)?", m.group(3))
                    put(pre + m.group(1) + " m", _num(nums[-1]) if nums else None, "mg")   # last = weighed
                    if "ideal" in m.group(3).lower() and len(nums) > 1:
                        put(pre + m.group(1) + " m ideal", _num(nums[0]), "mg")
                elif m := RE_DEP.match(c):
                    put(pre + "Dep volume", _num(m.group(1)), "µl")
                    put(pre + "Dep sps", _num(m.group(2)), "sps")
                elif m := RE_SOL.match(c):
                    if _num(m.group(1)) is not None:   # template default without volume = unused layer
                        put(pre + "Solvent", m.group(2))
                        put(pre + "Solvent volume", _num(m.group(1)), "ml")
                elif m := RE_EQ.match(c):
                    k = m.group(1).replace(" ", "")
                    put(pre + k, _num(m.group(2)), m.group(3))
                elif m := RE_KV.match(c):
                    k, v = m.group(1).strip(), m.group(2).strip()
                    if k.lower() in ("overview", "data in"):
                        continue                   # equipment table of the template
                    if k.lower() == "material" and v:
                        v = v.split()[0]           # 'CaIrO3 CIO' -> 'CaIrO3'
                    n = _num(v)
                    put(pre + k, n if n is not None else v)
                else:
                    plain.append(c)
            if plain and first.endswith(":"):
                put(pre + first.rstrip(":").strip(), "; ".join(plain))
    return params, units


def row_prefixes(tables) -> list[str]:
    """Layer prefix of every non-empty row of ``tables`` (lists of rows of cell texts, without the
    results table), in order: layer rows ('Material: ...') give '' for the first layer, then
    'L2 ', 'L3 ', ...; the capping layer 'cap '. The temperature blocks below ('LSCO | T_Dep = 900 °C',
    continued by rows with an empty or the same first cell) belong to the used layers in order: the n-th
    block gets the prefix of the n-th layer with a material. Other rows get ''."""
    out, used, layer, block, label = [], [], 0, 0, None
    for table in tables:
        for row in table:
            if not row:
                continue
            first = row[0]
            has_mat = any(c.lower().startswith("material") for c in row)
            if has_mat:
                layer += 1
            if first.lower().startswith("capping"):
                pre = "cap "
            elif has_mat and layer > 1:
                pre = f"L{layer} "
            else:
                pre = ""
            if has_mat:
                mat = next((re.sub(r"^material\s*:\s*", "", c, flags=re.I) for c in row
                            if c.lower().startswith("material")), "")
                if mat.strip():
                    used.append(pre)
            elif not first.lower().startswith("capping") and any(RE_EQ.match(c) for c in row[1:] if c):
                if first and not first.endswith(":") and first != label:
                    block += 1                       # 'LSCO | T_Dep = ...' starts the block of a layer
                    label = first
                if 0 < block <= len(used):
                    pre = used[block - 1]
            out.append(pre)
    return out


def parse_extra_fields(metadata) -> tuple[dict, dict]:
    """elabFTW 'extra fields' (templates with metadata) -> params, units."""
    if not metadata:
        return {}, {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return {}, {}
    params, units = {}, {}
    for k, f in (metadata.get("extra_fields") or {}).items():
        v = f.get("value") if isinstance(f, dict) else f
        if v in (None, ""):
            continue
        n = _num(str(v))
        params[k] = n if n is not None else v
        if isinstance(f, dict) and f.get("unit"):
            units[k] = f["unit"]
    return params, units


# ----------------------------------------------------------------- mapping
@dataclass
class Entry:
    sample: str
    fields: dict = field(default_factory=dict)      # columns of the samples table
    params: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)


def entry_from_entity(e: dict, kind: str = "experiments") -> Entry | None:
    title = _clean(e.get("title") or "")
    sample = guess_sample(title.replace("(", " ("))
    if not sample:
        return None
    params, units = parse_body(e.get("body") or e.get("body_html") or "")
    xp, xu = parse_extra_fields(e.get("metadata"))
    params.update(xp)
    units.update(xu)
    rest = title.split(sample, 1)[1] if sample in title else ""
    rest = rest[1:].strip() if rest.startswith("_") else ""      # 'CIO38_STO(001)': substrate after '_' 
    fields = {"elab_kind": kind, "elab_id": e.get("id"), "elab_modified": e.get("modified_at")}
    m = re.match(r"^([A-Za-z0-9]+)\s*(\(\s*\d[\d\s\-]*\))?", rest)
    if m:
        fields["substrate"] = m.group(1)
        if m.group(2):
            fields["orientation"] = m.group(2).replace(" ", "")
    if isinstance(params.get("Material"), str):
        fields["material"] = params["Material"]
    category = e.get("category_title") or ""
    fields["sample_type"] = "thin film" if "film" in category.lower() else None
    meta = {"elab: id": e.get("id"), "elab: title": title, "elab: date": e.get("date"),
            "elab: status": e.get("status_title"), "elab: category": category,
            "elab: link": e.get("sharelink"), "elab: tags": (e.get("tags") or "").replace("|", ", ")}
    params.update({k: v for k, v in meta.items() if v not in (None, "")})
    return Entry(sample, fields, params, units)


# -------------------------------------------------------------------- sync
@dataclass
class SyncReport:
    seen: int = 0
    updated: list = field(default_factory=list)
    created: list = field(default_factory=list)
    skipped: int = 0
    note: str = ""
    kept: list = field(default_factory=list)       # hand-set values that differ from elabFTW (kept)
    backup: str = ""

    def __str__(self):
        if self.note:
            return self.note
        return (f"{self.seen} entries checked, {len(self.created)} new sample(s), "
                f"{len(self.updated)} updated, {self.skipped} unchanged/ignored"
                + (f", {len(self.kept)} hand-set value(s) kept" if self.kept else "")
                + (f" (backup: {self.backup})" if self.backup else ""))


def apply_entry(db: Database, entry: Entry, force: bool = False, kept: list | None = None) -> str:
    """Write one entry into the database. Returns 'created', 'updated' or 'unchanged'.
    Parameters that were set by hand (any source other than elabFTW) are never overwritten or
    deleted; where elabFTW has a different value it is appended to ``kept`` as a text line."""
    s = db.get_sample(entry.sample)
    if s and not force and s.get("elab_id") == entry.fields.get("elab_id") and \
            s.get("elab_modified") == entry.fields.get("elab_modified"):
        return "unchanged"
    f = {k: v for k, v in entry.fields.items() if v not in (None, "")}
    if s is None:
        db.ensure_sample(entry.sample, f.pop("sample_type", None) or "thin film", **f)
        status = "created"
    else:
        f.pop("sample_type", None)
        # do not overwrite values the user typed in by hand
        for k in ("substrate", "orientation", "material"):
            if s.get(k):
                f.pop(k, None)
        db.update_sample(entry.sample, **f)
        status = "updated"
    params, units = dict(entry.params), dict(entry.units or {})
    if s is not None:
        try:
            mine = db.get_params(entry.sample)
            hand = {r.key: r.value for r in mine.itertuples() if r.source != SOURCE}
        except Exception:        # noqa: BLE001 – no protection is better than no sync
            hand = {}
        for k in [k for k in params if k in hand]:
            v = params.pop(k)
            units.pop(k, None)
            if v is not None and str(v).strip() != "" and str(v).strip() != str(hand[k]).strip():
                if kept is not None:
                    kept.append(f"{entry.sample}: {k} = {hand[k]} (by hand) kept, elabFTW has {v}")
    db.set_params(entry.sample, params, source=SOURCE, units=units, replace_source=True)
    return status


def sync(db: Database | None = None, cfg: dict | None = None, force: bool = False, log=print) -> SyncReport:
    cfg = cfg or load_config()
    if not is_configured(cfg):
        raise RuntimeError(f"elabFTW is not configured: create {CONFIG_PATH} with url and api_key")
    db = db or get_db()
    from .shared import claim_sync, release_sync
    other = claim_sync(db)              # shared database: one computer syncs for everybody
    if other:
        rep = SyncReport()
        rep.note = f"skipped, {other} is syncing right now"
        if log:
            log(str(rep))
        return rep
    try:
        from .shared import backup_local
        try:
            bk = backup_local(db.path)       # copy first; without it nothing is changed
        except Exception as exc:
            raise RuntimeError(f"sync cancelled: the backup of the database failed ({exc})") from exc
        rep = _sync(db, cfg, force)
        rep.backup = str(bk) if bk else ""
    finally:
        release_sync(db)
    if log:
        log(str(rep))
        for line in rep.kept:
            log("  " + line)
    return rep


def _sync(db: Database, cfg: dict, force: bool) -> SyncReport:
    client = Client(cfg)
    reparse = db.get_meta("elab_parser") != PARSER_VERSION
    force = force or reparse
    cats = [c.lower() for c in cfg.get("categories") or []]
    rep = SyncReport()
    for kind in cfg.get("entities") or ["experiments"]:
        for e in client.entities(kind):
            rep.seen += 1
            if cats and (e.get("category_title") or "").lower() not in cats:
                rep.skipped += 1
                continue
            sample = guess_sample(_clean(e.get("title") or "").replace("(", " ("))
            if not sample:
                rep.skipped += 1
                continue
            s = db.get_sample(sample)
            if s and not force and s.get("elab_id") == e.get("id") and s.get("elab_modified") == e.get("modified_at"):
                rep.skipped += 1
                continue
            if not (e.get("body") or e.get("body_html")):
                e = client.entity(kind, e["id"])
            entry = entry_from_entity(e, kind)
            if entry is None:
                rep.skipped += 1
                continue
            st = apply_entry(db, entry, force, rep.kept)
            if st == "created":
                rep.created.append(entry.sample)
            elif st == "updated":
                rep.updated.append(entry.sample)
            else:
                rep.skipped += 1
    db.set_meta("elab_last_sync", datetime.now().isoformat(timespec="seconds"))
    if reparse:
        db.set_meta("elab_parser", PARSER_VERSION)
    return rep


def due(db: Database | None = None) -> bool:
    """True if the last successful sync is older than one day (or the parser changed)."""
    db = db or get_db()
    if db.get_meta("elab_parser") != PARSER_VERSION:
        return True
    last = db.get_meta("elab_last_sync")
    if not last:
        return True
    try:
        return datetime.now() - datetime.fromisoformat(last) >= SYNC_INTERVAL
    except ValueError:
        return True


def import_json(path, db: Database | None = None) -> list[str]:
    """Import an elabFTW JSON export (one entity or a list) without the API."""
    db = db or get_db()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for e in data if isinstance(data, list) else [data]:
        entry = entry_from_entity(e, e.get("type") or "experiments")
        if entry is not None:
            apply_entry(db, entry, force=True)
            out.append(entry.sample)
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Sync synthesis parameters from elabFTW")
    ap.add_argument("--db", help="database file (default: ~/.evaluation_program/evalprog.sqlite)")
    ap.add_argument("--force", action="store_true", help="re-import unchanged entries")
    ap.add_argument("--if-due", action="store_true", help="only sync if the last sync is > 1 day old")
    ap.add_argument("--import-json", nargs="*", help="import exported JSON files instead of the API")
    a = ap.parse_args(argv)
    db = get_db(a.db)
    if a.import_json:
        for p in a.import_json:
            print(p, "->", ", ".join(import_json(p, db)) or "no sample name found")
        return 0
    if a.if_due and not due(db):
        print("last sync less than a day ago, nothing to do")
        return 0
    sync(db, force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
