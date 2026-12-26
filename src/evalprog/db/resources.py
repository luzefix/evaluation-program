"""Lab resources (substrates, precursors, ...) from the elabFTW inventory.

elabFTW keeps stock in *containers*: an item (resource) can sit in several storage places, each with
a quantity and a unit (``GET /api/v2/storage_units`` lists all of them with the full storage path and the
CAS number). Growths dated on or after :data:`BOOKING_START` are subtracted from these containers in
elabFTW (see :mod:`evalprog.db.bookings`); each booking leaves a comment ``[evalprog booking SAMPLE/SLOT]``
on the resource, which is how a booking is recognised and never done twice. Growths before
:data:`BOOKING_START` are ignored.

eLab stays the source of truth. The inventory read from it is kept in the sample database (meta key
``elab_inventory``, i.e. on the chair drive when the database is shared) and in
``~/.evaluation_program/elab_inventory.json``, so the tab works offline.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime

from evalprog.materials import USER_DIR

from . import elab

CACHE_PATH = USER_DIR / "elab_inventory.json"
SUBSTRATE_CATEGORIES = ("Substrate", "Substrates")
CHEMICAL_CATEGORIES = ("Chemicals", "Chemical")
CONSUMABLE_CATEGORIES = ("Consumables", "Consumable")
PIECES = "pcs"
# below this (in the item's unit) the stock counts as low, besides the 20 % rule
LOW_ABS = {PIECES: 3, "g": 1.0, "mg": 1000.0, "kg": 0.001, "L": 0.2, "mL": 50.0, "l": 0.2, "ml": 50.0}
LOW_FRACTION = 0.2
# mass units in mg
MASS_MG = {"mg": 1.0, "g": 1000.0, "kg": 1e6}

RE_PREC = re.compile(r"^(?:(L\d+|cap) )?Prec(\d+)$")
# growths from this date on are booked (subtracted in elabFTW); older ones are ignored
BOOKING_START = "2026-12-14"
BOOKING_TAG = "evalprog booking"
RE_BOOKED = re.compile(r"\[" + BOOKING_TAG + r" ([^\]]+)\]")


def booking_key(sample: str, slot: str) -> str:
    return f"{sample}/{slot}"


# AFM cantilevers: one piece is booked per change (button in the Resources tab)
CANTILEVERS = ("SSS", "PPP")
CANTILEVER_SAMPLE = "AFM"               # booking key AFM/cantilever SSS 2026-12-15 13:45:02


def cantilever_alias(kind: str) -> str:
    return f"cantilever:{kind}"


def is_cantilever(title: str, kind: str | None = None) -> bool:
    """Title names an AFM cantilever type (whole word, e.g. 'SSS-NCHR', 'AFM tips PPP-FMR')."""
    kinds = (kind,) if kind else CANTILEVERS
    return any(re.search(rf"(?<![A-Za-z]){k}(?![A-Za-z])", title or "", re.I) for k in kinds)


def cantilever_candidates(stock: list["StockItem"], kind: str) -> list["StockItem"]:
    """Resources that may hold cantilevers of ``kind`` (best first: pieces, AFM / cantilever / tip in the name)."""
    hits = [s for s in stock if is_cantilever(s.title, kind)]

    def score(s):
        t = s.title.lower()
        return (-(s.unit in ("", PIECES)), -any(w in t for w in ("cantilever", "afm", "tip", "probe")),
                s.title.lower())
    return sorted(hits, key=score)


# ------------------------------------------------------------------ model
@dataclass
class Container:
    id: int
    qty: float | None
    unit: str
    location: str
    created: str = ""
    modified: str = ""
    storage_id: int = 0


@dataclass
class StockItem:
    id: int
    title: str
    category: str = ""
    status: str = ""
    cas: str = ""
    containers: list[Container] = field(default_factory=list)
    booked: list[str] = field(default_factory=list)     # booking keys found in the comments

    @property
    def kind(self) -> str:
        if self.category in SUBSTRATE_CATEGORIES:
            return "substrate"
        if self.category in CHEMICAL_CATEGORIES:
            return "chemical"
        if self.category in CONSUMABLE_CATEGORIES:
            return "consumable"
        return "other"

    @property
    def unit(self) -> str:
        units = [c.unit for c in self.containers if c.unit]
        return units[0] if units else ""

    @property
    def quantity(self) -> float | None:
        """Sum over the containers (converted to the first container's unit if they differ in mass units)."""
        if not self.containers:
            return None
        u = self.unit
        tot, any_q = 0.0, False
        for c in self.containers:
            if c.qty is None:
                continue
            q = c.qty
            if c.unit != u:
                if c.unit in MASS_MG and u in MASS_MG:
                    q = q * MASS_MG[c.unit] / MASS_MG[u]
                else:
                    continue
            tot += q
            any_q = True
        return tot if any_q else None

    @property
    def locations(self) -> list[str]:
        return list(dict.fromkeys(c.location for c in self.containers if c.location))

    @property
    def since(self) -> str:
        """Date (YYYY-MM-DD) the eLab quantity was last changed: usage after it is not in eLab yet."""
        d = [c.modified or c.created for c in self.containers if (c.modified or c.created)]
        return max(d)[:10] if d else ""


def _unit(u) -> str:
    u = (u or "").strip()
    return PIECES if u in ("•", "•", "", "pcs", "pc", "Stk", "?") or not u.isprintable() else u


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def build(items: list[dict], units: list[dict]) -> list[StockItem]:
    """Stock items from the item list (``GET items``) and the containers (``GET storage_units``)."""
    out: dict[int, StockItem] = {}
    for it in items:
        try:
            iid = int(it["id"])
        except (KeyError, TypeError, ValueError):
            continue
        out[iid] = StockItem(iid, elab._clean(it.get("title") or ""), it.get("category_title") or "",
                             it.get("status_title") or "")
    seen = set()
    for u in units:
        if u.get("page") not in (None, "database", "items"):
            continue
        try:
            iid = int(u["entity_id"])
        except (KeyError, TypeError, ValueError):
            continue
        si = out.get(iid)
        if si is None:          # a resource of another team: title only from the container
            si = out[iid] = StockItem(iid, elab._clean(u.get("entity_title") or ""), "", "")
        cas = (u.get("cas_number") or "").strip()
        if cas and cas not in si.cas.split(", "):
            si.cas = f"{si.cas}, {cas}" if si.cas else cas
        cid = u.get("container2item_id")
        if cid is not None and (iid, cid) in seen:      # one row per compound of a mixture
            continue
        seen.add((iid, cid))
        si.containers.append(Container(int(cid or 0), _f(u.get("qty_stored")), _unit(u.get("qty_unit")),
                                       (u.get("full_path") or u.get("storage_name") or "").strip(),
                                       u.get("created_at") or "", u.get("modified_at") or "",
                                       int(u.get("storage_id") or 0)))
    return sorted(out.values(), key=lambda s: (s.category.lower(), s.title.lower()))


def booked_keys(comments) -> list[str]:
    out = []
    for c in comments or []:
        out += RE_BOOKED.findall(str(c.get("comment") or ""))
    return out


RE_BOOK_AMOUNT = re.compile(r"\[" + BOOKING_TAG + r" ([^\]]+)\][^\n]*?: −([0-9.eE+-]+) (piece|mg) for ")
RE_STORNO = re.compile(r"\[evalprog storno ([^\]]+)\]")


def booking_amounts(comments) -> dict[str, tuple[float, str]]:
    """{booking key: (amount, 'piece' | 'mg')} of the booking comments."""
    out = {}
    for c in comments or []:
        m = RE_BOOK_AMOUNT.search(str(c.get("comment") or ""))
        if m and _f(m.group(2)) is not None:
            out[m.group(1)] = (float(m.group(2)), m.group(3))
    return out


def stornoed_keys(comments) -> list[str]:
    out = []
    for c in comments or []:
        out += RE_STORNO.findall(str(c.get("comment") or ""))
    return out


def fetch(client: elab.Client) -> list[StockItem]:
    items = list(client.entities("items"))
    try:
        units = client.get_json("storage_units")
    except Exception:                       # elabFTW < 5.1: no inventory
        units = []
    stock = build(items, units if isinstance(units, list) else [])
    for s in stock:                         # bookings already done (comments of substrates and chemicals)
        if s.kind != "other" or is_cantilever(s.title):
            try:
                s.booked = booked_keys(client.get_json(f"items/{s.id}/comments"))
            except Exception:
                pass
    return stock


# ------------------------------------------------------------------ cache
def save_cache(stock: list[StockItem], path=None):
    p = path or CACHE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {"fetched": datetime.now().isoformat(timespec="seconds"), "items": _items_json(stock)}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def load_cache(path=None) -> tuple[list[StockItem], str]:
    p = path or CACHE_PATH
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return _from_json(data.get("items", [])), data.get("fetched", "")
    except (OSError, ValueError, KeyError, TypeError):
        return [], ""


DB_META_KEY = "elab_inventory"


def _items_json(stock: list[StockItem]) -> list[dict]:
    return [{**s.__dict__, "containers": [c.__dict__ for c in s.containers]} for s in stock]


def _from_json(items: list[dict]) -> list[StockItem]:
    out = []
    for d in items:
        d = dict(d)
        cs = [Container(**c) for c in d.pop("containers", [])]
        out.append(StockItem(**d, containers=cs))
    return out


def save_to_db(db, stock: list[StockItem]) -> bool:
    """Keep the inventory in the sample database (on the chair drive when it is shared: write lock,
    backups and the offline copy of the database apply). Written only when something changed."""
    items = _items_json(stock)
    old = db.get_meta(DB_META_KEY)
    try:
        if old and json.loads(old).get("items") == items:
            return False
    except ValueError:
        pass
    db.set_meta(DB_META_KEY, json.dumps({"fetched": datetime.now().isoformat(timespec="seconds"),
                                         "items": items}, ensure_ascii=False))
    return True


def load_from_db(db) -> tuple[list[StockItem], str]:
    try:
        data = json.loads(db.get_meta(DB_META_KEY) or "")
        return _from_json(data.get("items", [])), data.get("fetched", "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return [], ""


# ------------------------------------------------------------ history (stock over time)
LOG_META_KEY = "elab_inventory_log"
LOG_MAX = 5000                   # snapshots kept (one per change of any quantity)


def _snapshot(stock: list[StockItem]) -> dict[str, float]:
    return {str(s.id): round(s.quantity, 4) for s in stock if s.quantity is not None}


def log_snapshot(db, stock: list[StockItem], now: str | None = None) -> bool:
    """Append the quantities of all resources to the stock log (sample database, shared like the inventory)
    when any of them differs from the last entry. Returns True when something was written."""
    snap = _snapshot(stock)
    if not snap:
        return False
    try:
        data = json.loads(db.get_meta(LOG_META_KEY) or "")
    except (ValueError, TypeError):
        data = {}
    log = data.get("log", [])
    if log and log[-1].get("q") == snap:
        names_same = all(data.get("items", {}).get(str(s.id), {}).get("title") == s.title for s in stock)
        if names_same:
            return False
    items = data.get("items", {})
    for s in stock:
        items[str(s.id)] = {"title": s.title, "unit": s.unit, "kind": s.kind}
    if not log or log[-1].get("q") != snap:
        log.append({"t": now or datetime.now().isoformat(timespec="seconds"), "q": snap})
    db.set_meta(LOG_META_KEY, json.dumps({"items": items, "log": log[-LOG_MAX:]}, ensure_ascii=False,
                                         separators=(",", ":")))
    return True


def load_log(db) -> tuple[dict[int, dict], list[tuple[str, dict[int, float]]]]:
    """({id: {title, unit, kind}}, [(time, {id: quantity})]) oldest first."""
    try:
        data = json.loads(db.get_meta(LOG_META_KEY) or "")
        items = {int(k): v for k, v in data.get("items", {}).items()}
        log = [(e["t"], {int(k): float(v) for k, v in e["q"].items()}) for e in data.get("log", [])]
        return items, log
    except (ValueError, KeyError, TypeError, AttributeError):
        return {}, []


def stock_series(log, item_id: int) -> tuple[list[str], list[float]]:
    """Times and quantities of one resource from the log (only where it was present)."""
    t = [e[0] for e in log if item_id in e[1]]
    q = [e[1][item_id] for e in log if item_id in e[1]]
    return t, q


def consumption_series(item: StockItem, uses: list[Use]) -> tuple[list[str], list[float]]:
    """Cumulative consumption by the growths (dates, running sum in the item's unit; sample database).
    Growths without a date or whose unit does not fit are left out."""
    pts: list[tuple[str, float]] = []
    for u in sorted(uses, key=lambda u: u.date):
        if not u.date:
            continue
        v = to_unit(u.amount, u.what, item.unit) if item.unit else None
        if v is None and item.kind == "substrate":
            v = u.amount
        if v is not None:
            pts.append((u.date, v))
    ts, cum, tot = [], [], 0.0
    for d, v in pts:
        tot += v
        ts.append(d)
        cum.append(tot)
    return ts, cum


def refresh(cfg: dict | None = None, path=None) -> list[StockItem]:
    cfg = cfg or elab.load_config()
    if not elab.is_configured(cfg):
        raise ValueError("elabFTW is not set up (Database tab, Connection …).")
    stock = fetch(elab.Client(cfg))
    save_cache(stock, path)
    return stock


def refresh_in_background(on_done) -> threading.Thread | None:
    """``on_done(stock_or_None, error_or_None)`` is called from the worker thread."""
    def run():
        try:
            on_done(refresh(), None)
        except Exception as exc:
            on_done(None, exc)

    th = threading.Thread(target=run, name="elab-inventory", daemon=True)
    th.start()
    return th


# ------------------------------------------------------------ settings (minimum stock, manual assignments)
SETTINGS_KEY = "resource_settings"
# samples from which nothing is subtracted (old growths entered later); an own key, so that a program
# version that does not know it keeps it when it saves the other settings
NO_BOOKING_KEY = "resource_no_booking"


def load_settings(db) -> dict:
    """``{"min": {item id: minimum in the item's unit}, "alias": {"chem:name" / "sub:text": item id}}``,
    kept in the sample database (shared on the chair drive)."""
    try:
        d = json.loads(db.get_meta(SETTINGS_KEY) or "{}")
    except (ValueError, AttributeError, TypeError):
        d = {}
    try:
        off = [str(n) for n in json.loads(db.get_meta(NO_BOOKING_KEY) or "[]")]
    except (ValueError, AttributeError, TypeError):
        off = []
    return {"no_booking": off,
            "min": {str(k): v for k, v in (d.get("min") or {}).items()},
            "alias": dict(d.get("alias") or {}),
            "substrate": {str(k): str(v) for k, v in (d.get("substrate") or {}).items()}}


def save_settings(db, settings: dict):
    rest = {k: v for k, v in settings.items() if k != "no_booking"}
    db.set_meta(SETTINGS_KEY, json.dumps(rest, ensure_ascii=False))


def set_booking(db, sample: str, on: bool):
    """Whether the growth of ``sample`` (substrate and precursors) is subtracted from the stock."""
    off = set(load_settings(db)["no_booking"])
    off = off - {sample} if on else off | {sample}
    db.set_meta(NO_BOOKING_KEY, json.dumps(sorted(off), ensure_ascii=False))


# --------------------------------------------- substrate of a new growth
# Whether a new thin-film sample took a substrate from the stock is asked when the sample is created
# (old growths entered later must not lower the count). Kept per sample in the resource settings:
SUB_NO = "no"            # no substrate subtracted (e.g. old data entered later)
SUB_YES = "yes"          # subtract one, the automatic booking does it
SUB_BOOKED = "booked"    # subtracted right when the sample was created
DEFAULT_SUBSTRATE = ("sto", "boe")      # words of the substrate that is asked for


def substrate_choice(db, sample: str) -> str | None:
    """SUB_NO / SUB_YES / SUB_BOOKED, or None if nobody was asked for this sample yet."""
    return load_settings(db)["substrate"].get(sample)


def set_substrate_choice(db, sample: str, choice: str):
    st = load_settings(db)
    st["substrate"][sample] = choice
    save_settings(db, st)


def substrate_skip(settings: dict) -> set[str]:
    """Booking keys that must not be booked automatically: substrates answered No (or booked already),
    and everything of the samples in ``no_booking``."""
    slots = ["substrate"] + [f"{layer}Prec{n}" for layer in ("", "L2 ", "L3 ", "L4 ", "cap ") for n in range(1, 10)]
    return ({booking_key(n, "substrate") for n, c in (settings.get("substrate") or {}).items()
             if c in (SUB_NO, SUB_BOOKED)}
            | {booking_key(n, s) for n in settings.get("no_booking") or [] for s in slots})


def default_substrate(stock: list[StockItem]) -> StockItem | None:
    """The STO BOE substrate of the stock (the one with the fewest extra words in its title)."""
    hits = [s for s in stock if s.kind == "substrate" and all(w in tokens(s.title) for w in DEFAULT_SUBSTRATE)]
    return min(hits, key=lambda s: len(tokens(s.title))) if hits else None


def alias_key(kind: str, text: str) -> str:
    """kind 'chem' (precursor name) or 'sub' (substrate text), normalised."""
    return f"{kind}:{' '.join(tokens(text))}"


# ------------------------------------------------------------ matching
ROMAN = re.compile(r"\((?:i{1,3}|iv|v|vi{0,3})\)", re.I)


def tokens(text: str) -> list[str]:
    t = ROMAN.sub(" ", (text or "").lower())
    return [w for w in re.split(r"[^0-9a-zäöüß]+", t) if w]


def _tok_eq(a: str, b: str) -> bool:
    if len(a) < 6 or len(b) < 6:
        return a == b
    return a[:6] == b[:6]


def _covers(need: list[str], have: list[str]) -> bool:
    return all(any(_tok_eq(n, h) for h in have) for n in need)


def match_chemical(name: str, stock: list[StockItem]) -> StockItem | None:
    """The chemical whose title is the precursor name (same words, oxidation states ignored)."""
    if not (name or "").strip():
        return None
    low = name.strip().lower()
    chems = [s for s in stock if s.kind == "chemical"]
    for s in chems:
        if s.title.lower() == low:
            return s
    nt = tokens(name)
    hits = [s for s in chems if nt and _covers(tokens(s.title), nt) and _covers(nt, tokens(s.title))]
    return hits[0] if len(hits) == 1 else None


def match_substrate(texts: list[str], stock: list[StockItem]) -> StockItem | None:
    """The substrate whose title words all appear in the texts (most specific one wins)."""
    have = [t for x in texts for t in tokens(x)]
    if not have:
        return None
    best, n = None, 0
    for s in stock:
        if s.kind != "substrate":
            continue
        need = tokens(s.title)
        if need and _covers(need, have) and len(need) > n:
            best, n = s, len(need)
    return best


# ------------------------------------------------------------- usage
@dataclass
class Use:
    sample: str
    date: str
    amount: float           # mg for chemicals, pieces for substrates
    what: str               # e.g. 'L2 Prec1' or 'substrate'


@dataclass
class Unmatched:
    sample: str
    date: str
    kind: str               # 'chem' or 'sub'
    text: str               # precursor name / substrate text that found no resource
    slot: str


def usage(db, stock: list[StockItem], aliases: dict | None = None,
          missing: list | None = None) -> dict[int, list[Use]]:
    """Every use of a stock item by the samples in the database (growth parameters from eLab).
    ``aliases`` (see :func:`alias_key`) assign names by hand; names that match nothing are appended
    to ``missing`` as :class:`Unmatched`."""
    aliases = aliases or {}
    by_id = {s.id: s for s in stock}
    out: dict[int, list[Use]] = {}
    con = db.con
    samples = {r["id"]: dict(r) for r in con.execute("SELECT id, name, substrate, orientation FROM samples")}
    chems: dict[str, StockItem | None] = {}       # the same few names come up in every growth
    subs: dict[tuple, StockItem | None] = {}

    def chemical(name):
        if name not in chems:
            chems[name] = match_chemical(name, stock)
        return chems[name]

    def substrate(*texts):
        if texts not in subs:
            subs[texts] = match_substrate(list(texts), stock)
        return subs[texts]

    params: dict[int, dict] = {}
    for r in con.execute("SELECT sample_id, key, value, num FROM sample_params"):
        params.setdefault(r["sample_id"], {})[r["key"]] = (r["value"], r["num"])
    for sid, p in params.items():
        s = samples.get(sid)
        if s is None:
            continue
        date = str((p.get("elab: date") or ("", None))[0] or "")[:10]
        for key, (val, _num) in p.items():
            m = RE_PREC.match(key)
            if not m or not val:
                continue
            mass = p.get(key + " m", (None, None))[1]
            chem = by_id.get(aliases.get(alias_key("chem", str(val)))) or chemical(str(val))
            if chem is not None:
                out.setdefault(chem.id, []).append(Use(s["name"], date, float(mass or 0.0), key))
            elif missing is not None and counts(Use(s["name"], date, 0.0, key)):
                missing.append(Unmatched(s["name"], date, "chem", str(val), key))
        # a growth entry (has precursors or a substrate parameter) uses one substrate piece
        sub_txt = str((p.get("Substrate") or ("", None))[0] or "")
        if sub_txt or any(RE_PREC.match(k) for k in p):
            txt = sub_txt or " ".join(x for x in (s["substrate"], s["orientation"]) if x)
            sub = by_id.get(aliases.get(alias_key("sub", txt))) if txt else None
            if sub is None and sub_txt:
                sub = substrate(sub_txt)
            if sub is None:
                sub = substrate(s["substrate"] or "", s["orientation"] or "") \
                    if s["substrate"] else None
            if sub is not None:
                out.setdefault(sub.id, []).append(Use(s["name"], date, 1.0, "substrate"))
            elif missing is not None and counts(Use(s["name"], date, 1.0, "substrate")):
                missing.append(Unmatched(s["name"], date, "sub", txt or "(no substrate given)", "substrate"))
    for v in out.values():
        v.sort(key=lambda u: (u.date, u.sample), reverse=True)
    return out


@dataclass
class Row:
    item: StockItem
    used: float | None          # pending: counted uses not booked in eLab yet (item unit)
    n_used: int
    remaining: float | None
    level: str                  # 'ok', 'low', 'empty', 'unknown'
    minimum: float | None = None   # own reorder limit (item unit), set in the tab


def counts(u: Use, start: str = None) -> bool:
    """Is this use after the start of booking (older growths are ignored)?"""
    return bool(u.date) and u.date >= (start or BOOKING_START)


def to_unit(amount: float, what: str, unit: str) -> float | None:
    """A use (mg, or pieces for a substrate) in the unit of a container."""
    if what == "substrate":
        return amount if unit == PIECES else None
    if unit in MASS_MG:
        return amount / MASS_MG[unit]
    return None


def _used_in_unit(item: StockItem, uses: list[Use], skip=()) -> tuple[float | None, int]:
    """Uses that count but are not booked in eLab yet ('pending'), in the item's unit.
    ``skip``: booking keys that are not booked (see :func:`substrate_skip`)."""
    new = [u for u in uses if counts(u) and booking_key(u.sample, u.what) not in item.booked
           and booking_key(u.sample, u.what) not in skip]
    if not new:
        return 0.0, 0
    if item.kind == "substrate" or item.unit == PIECES:
        return float(len({u.sample for u in new})), len(new)
    if item.unit in MASS_MG:
        return sum(u.amount for u in new) / MASS_MG[item.unit], len(new)
    return None, len(new)


def level(qty: float | None, remaining: float | None, unit: str, absolute: bool = True,
          minimum: float | None = None) -> str:
    """'empty', 'low', 'ok' or 'unknown'. ``absolute``: also use the per-unit limit (LOW_ABS) –
    off for things nobody tracks (a single glue tube is not 'low')."""
    if remaining is None:
        return "unknown"
    if remaining <= 0:
        return "empty"
    if minimum is not None:                 # an own limit replaces the default rules
        return "low" if remaining <= minimum else "ok"
    lim = LOW_ABS.get(unit) if absolute else None
    if (lim is not None and remaining <= lim) or (qty and remaining <= LOW_FRACTION * qty):
        return "low"
    return "ok"


def rows(stock: list[StockItem], uses: dict[int, list[Use]], minimums: dict | None = None,
         skip=()) -> list[Row]:
    """``minimums``: {str(item id): own reorder limit in the item's unit}; ``skip``: booking keys
    that are not booked (see :func:`substrate_skip`)."""
    minimums = minimums or {}
    out = []
    for it in stock:
        used, n = _used_in_unit(it, uses.get(it.id, []), skip)
        q = it.quantity
        rem = None if q is None else (q - used if used is not None else q)
        mn = _f(minimums.get(str(it.id)))
        out.append(Row(it, used, n, rem, level(q, rem, it.unit, it.kind == "substrate" or n > 0, mn), mn))
    return out
