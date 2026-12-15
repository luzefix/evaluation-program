"""Stock changes in the elabFTW inventory: book growths, transfer (e.g. terminate substrates), use, delivery.

Every change PATCHes the quantity of a container (``/items/{id}/containers/{container}``) and leaves a
comment on the resource saying what changed, so the history stays readable in elabFTW. Growth bookings
carry the tag ``[evalprog booking SAMPLE/SLOT]``; before a booking the comments are read again, so a
growth is subtracted only once, whichever PC books it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

from . import elab
from . import resources as R

EPS = 1e-9


def api_unit(unit: str) -> str:
    return "•" if unit == R.PIECES else unit


def writer() -> elab.Client:
    """Client with the key of the last user picked in the program (else the sync key)."""
    from . import elab_users
    users = elab_users.Users()
    name = users.last if users.last in users.names() else elab_users.SYNC_USER
    return elab_users.client_for(name)


def _json(client: elab.Client, method: str, path: str, data: dict):
    return client._request(method, path, json.dumps(data).encode("utf-8"), "application/json")


def comment(client: elab.Client, iid: int, text: str):
    _json(client, "POST", f"items/{int(iid)}/comments", {"comment": text})


def containers(client: elab.Client, iid: int) -> list[dict]:
    cs = client.get_json(f"items/{int(iid)}/containers")
    return cs if isinstance(cs, list) else []


def set_qty(client: elab.Client, iid: int, cid: int, qty: float):
    _json(client, "PATCH", f"items/{int(iid)}/containers/{int(cid)}",
          {"action": "update", "qty_stored": round(max(qty, 0.0), 6)})


def _factor(unit: str, base: str) -> float | None:
    """Container unit -> base unit ('mg' or pieces)."""
    unit = R._unit(unit)
    if base == R.PIECES:
        return 1.0 if unit == R.PIECES else None
    return R.MASS_MG.get(unit)


def _fmt(v: float) -> str:
    return f"{v:.4g}"


def take(client: elab.Client, iid: int, amount: float, base: str) -> tuple[list[str], float]:
    """Subtract ``amount`` (in mg or pieces) from the containers of a resource, the smallest
    (opened) one first. Returns (changes, shortfall in base units)."""
    usable = []
    for c in containers(client, iid):
        f, q = _factor(c.get("qty_unit"), base), R._f(c.get("qty_stored"))
        if f is not None and q is not None:
            usable.append((q * f, f, c))
    if not usable:
        raise ValueError(f"resource #{iid} has no container counted in "
                         f"{'pieces' if base == R.PIECES else 'mg / g / kg'}")
    usable.sort(key=lambda t: (t[0] <= 0, t[0]))
    rest, changes = amount, []
    for have, f, c in usable:
        if rest <= EPS:
            break
        d = min(have, rest)
        if d <= 0:
            continue
        new = (have - d) / f
        set_qty(client, iid, c["id"], new)
        changes.append(f"{c.get('full_path') or c.get('storage_name') or 'container'} #{c['id']}: "
                       f"{_fmt(have / f)} → {_fmt(new)} {R._unit(c.get('qty_unit'))}")
        rest -= d
    return changes, max(rest, 0.0)


def add(client: elab.Client, iid: int, amount: float, base: str, storage_id: int | None = None) -> str:
    """Add ``amount`` to the first container of the resource with a matching unit, or create one
    in ``storage_id``."""
    for c in containers(client, iid):
        f, q = _factor(c.get("qty_unit"), base), R._f(c.get("qty_stored"))
        if f is not None and q is not None and (storage_id is None or int(c.get("storage_id") or 0) == storage_id):
            new = q + amount / f
            set_qty(client, iid, c["id"], new)
            return (f"{c.get('full_path') or 'container'} #{c['id']}: {_fmt(q)} → {_fmt(new)} "
                    f"{R._unit(c.get('qty_unit'))}")
    if not storage_id:
        raise ValueError(f"resource #{iid} has no container to add to; pick a storage place")
    unit = R.PIECES if base == R.PIECES else "mg"
    _json(client, "POST", f"items/{int(iid)}/containers/{int(storage_id)}",
          {"qty_stored": round(amount, 6), "qty_unit": api_unit(unit)})
    return f"new container in storage #{storage_id}: {_fmt(amount)} {unit}"


# ------------------------------------------------------------ growths
@dataclass
class Booking:
    item_id: int
    title: str
    sample: str
    slot: str           # 'Prec1', 'L2 Prec2', 'substrate'
    amount: float       # mg, or pieces for a substrate
    date: str

    @property
    def key(self) -> str:
        return R.booking_key(self.sample, self.slot)

    @property
    def base(self) -> str:
        return R.PIECES if self.slot == "substrate" else "mg"

    def text(self) -> str:
        unit = "piece" if self.base == R.PIECES else "mg"
        return f"{self.title}: −{self.amount:g} {unit} for {self.sample} ({self.slot}, growth {self.date})"


def pending(db, stock: list[R.StockItem], start: str | None = None) -> list[Booking]:
    """Growths on or after the start date that are not booked yet (a precursor only once it is weighed;
    a substrate not if the answer for the sample was No, see :func:`resources.substrate_choice`)."""
    st = R.load_settings(db)
    uses = R.usage(db, stock, st["alias"])
    skip = R.substrate_skip(st)
    subs_booked = {k for it in stock for k in it.booked if k.endswith("/substrate")}   # one per sample
    out = []
    for it in stock:
        for u in uses.get(it.id, []):
            key = R.booking_key(u.sample, u.what)
            if not R.counts(u, start) or key in it.booked or key in skip:
                continue
            if u.what == "substrate" and key in subs_booked:
                continue
            if u.what != "substrate" and not u.amount:
                continue
            out.append(Booking(it.id, it.title, u.sample, u.what, u.amount, u.date))
    return sorted(out, key=lambda b: (b.date, b.sample, b.slot))


def book(client: elab.Client, b: Booking) -> str:
    """Subtract one growth; '' if it was booked in the meantime (by another PC)."""
    if b.key in R.booked_keys(client.get_json(f"items/{b.item_id}/comments")):
        return ""
    changes, short = take(client, b.item_id, b.amount, b.base)
    txt = f"[{R.BOOKING_TAG} {b.key}] {b.text()}. " + "; ".join(changes)
    if short > EPS:
        txt += f". Stock was short by {short:g} {'pieces' if b.base == R.PIECES else 'mg'}: please count."
    comment(client, b.item_id, txt)
    return txt


def undecided(db, todo: list[Booking]) -> list[Booking]:
    """Substrate bookings of samples nobody was asked about yet (to be asked before booking)."""
    st = R.load_settings(db)["substrate"]
    return [b for b in todo if b.slot == "substrate" and b.sample not in st]


def book_substrate(client: elab.Client, item: R.StockItem, sample: str, date: str) -> str:
    """Subtract one substrate piece for a new sample right away (same key as the automatic booking,
    so it is never booked twice)."""
    return book(client, Booking(item.id, item.title, sample, "substrate", 1.0, date))


def book_all(client: elab.Client, todo: list[Booking], log=None) -> tuple[list[str], list[tuple[Booking, str]], list[str]]:
    """Book the given growths; returns (texts of done bookings, [(booking, error)], [(item id, key)] now booked).
    Needs no database, so it can run in a worker thread."""
    done, errors, keys = [], [], []
    for b in todo:
        try:
            t = book(client, b)
            keys.append((b.item_id, b.key))
            if t:
                done.append(t)
                if log:
                    log(t)
        except Exception as exc:
            errors.append((b, str(exc)))
    return done, errors, keys


def mark_booked(stock: list[R.StockItem], keys):
    by_id = {s.id: s for s in stock}
    for iid, key in keys:
        if iid in by_id and key not in by_id[iid].booked:
            by_id[iid].booked.append(key)


def book_pending(db, stock: list[R.StockItem], client: elab.Client | None = None, log=None):
    """Book every pending growth (same thread as ``db``); returns (done texts, [(booking, error)])."""
    todo = pending(db, stock)
    if not todo:
        return [], []
    done, errors, keys = book_all(client or writer(), todo, log)
    mark_booked(stock, keys)
    return done, errors


# ------------------------------------------------------------- by hand
def transfer(client: elab.Client, src: R.StockItem, dst: R.StockItem, n: float, note: str = "") -> list[str]:
    """Move ``n`` pieces from one resource to another (e.g. STO (001) -> STO (001) BOE terminated).
    The new pieces go to a container of ``dst`` in the place the old ones came from (created if needed)."""
    changes, short = take(client, src.id, n, R.PIECES)
    if short > EPS:
        raise ValueError(f"{src.title}: only {n - short:g} pieces in stock (changed: {'; '.join(changes)})")
    storage = next((c.storage_id for c in src.containers if c.storage_id), None)
    added = add(client, dst.id, n, R.PIECES, storage) if storage else add(client, dst.id, n, R.PIECES)
    extra = f" ({note})" if note else ""
    comment(client, src.id, f"[evalprog transfer] −{n:g} pieces → {dst.title}{extra}. " + "; ".join(changes))
    comment(client, dst.id, f"[evalprog transfer] +{n:g} pieces from {src.title}{extra}. {added}")
    return changes + [added]


def use(client: elab.Client, item: R.StockItem, amount: float, unit: str, note: str = "") -> list[str]:
    """Take an amount by hand (unit: pcs, mg, g, kg)."""
    base = R.PIECES if unit == R.PIECES else "mg"
    amt = amount if base == R.PIECES else amount * R.MASS_MG[unit]
    changes, short = take(client, item.id, amt, base)
    txt = f"[evalprog use] −{amount:g} {unit}" + (f" ({note})" if note else "") + ". " + "; ".join(changes)
    if short > EPS:
        txt += f". Stock was short by {short:g} {base}."
    comment(client, item.id, txt)
    return changes


def deliver(client: elab.Client, item: R.StockItem, qty: float, unit: str, storage_id: int, note: str = "") -> str:
    """A new bottle / box: a new container in ``storage_id``."""
    _json(client, "POST", f"items/{item.id}/containers/{int(storage_id)}",
          {"qty_stored": round(qty, 6), "qty_unit": api_unit(unit)})
    txt = f"[evalprog delivery] +{qty:g} {unit} in storage #{storage_id}" + (f" ({note})" if note else "")
    comment(client, item.id, txt)
    return txt


def cancel(client: elab.Client, item: R.StockItem, key: str, note: str = "") -> str:
    """Take a growth booking back (the growth was deleted or entered wrongly): the booked amount is
    added to the stock again and the comment ``[evalprog storno KEY]`` is left. The key stays 'booked',
    so the growth is not booked a second time. Returns '' if it was cancelled before."""
    comments = client.get_json(f"items/{int(item.id)}/comments")
    if key in R.stornoed_keys(comments):
        return ""
    amounts = R.booking_amounts(comments)
    if key not in amounts:
        raise ValueError(f"no booking '{key}' found on {item.title}")
    amount, unit = amounts[key]
    base = R.PIECES if unit == "piece" else "mg"
    added = add(client, item.id, amount, base)
    txt = (f"[evalprog storno {key}] +{amount:g} {unit} back" + (f" ({note})" if note else "") + f". {added}")
    comment(client, item.id, txt)
    return txt


def set_stock(client: elab.Client, item: R.StockItem, container_id: int, qty: float, note: str = "") -> str:
    """Stocktaking: set one container to the counted quantity; the difference is written as a comment."""
    c = next((c for c in item.containers if c.id == container_id), None)
    if c is None:
        raise ValueError("container not found")
    set_qty(client, item.id, container_id, qty)
    old = "?" if c.qty is None else _fmt(c.qty)
    txt = (f"[evalprog inventory] {c.location or 'container'} #{container_id}: {old} → {_fmt(qty)} {c.unit}"
           + (f" ({note})" if note else ""))
    comment(client, item.id, txt)
    return txt


# ------------------------------------------------------------ AFM cantilevers
def cantilever_key(kind: str, when: datetime) -> str:
    return R.booking_key(R.CANTILEVER_SAMPLE, f"cantilever {kind} {when:%Y-%m-%d %H:%M:%S}")


def cantilever_change(client: elab.Client, iid: int, title: str, kind: str, note: str = "",
                      when: datetime | None = None) -> str:
    """One cantilever of ``kind`` ('SSS', 'PPP') was mounted at the AFM: subtract 1 piece. The comment
    has the form of a growth booking, so 'Cancel a booking' (storno) can give it back."""
    when = when or datetime.now()
    key = cantilever_key(kind, when)
    changes, short = take(client, iid, 1, R.PIECES)
    note = " ".join(note.split())
    txt = (f"[{R.BOOKING_TAG} {key}] {title}: −1 piece for AFM ({kind} cantilever changed "
           f"{when:%d.%m.%Y %H:%M}" + (f", {note}" if note else "") + "). " + "; ".join(changes))
    if short > EPS:
        txt += ". Stock was empty: please count."
    comment(client, iid, txt)
    return txt


def create_item(client: elab.Client, title: str, category: str = "Consumables") -> int:
    """A new resource (item) in elabFTW with this title, in the category of that name if it exists."""
    cat = None
    try:
        for t in client.get_json("items_types") or []:
            if str(t.get("title") or "").strip().lower() == category.lower():
                cat = int(t["id"])
                break
    except Exception:
        pass
    _, headers, _ = _json(client, "POST", "items", {"category_id": cat} if cat else {})
    loc = headers.get("Location") or headers.get("location") or ""
    iid = loc.rstrip("/").rsplit("/", 1)[-1]
    if not iid.isdigit():
        raise RuntimeError("elabFTW did not return the id of the new resource.")
    fields = {"title": title}
    if cat:
        fields["category"] = cat          # POST ignores the category: set it afterwards
    _json(client, "PATCH", f"items/{int(iid)}", fields)
    comment(client, int(iid), "[evalprog new resource] created from the Resources tab (AFM cantilever change)")
    return int(iid)
