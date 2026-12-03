"""elabFTW users with their own API key (user selection).

User list: ``~/.evaluation_program/elab_users.json`` = {"last": "<name>", "users": ["<name>", ...],
"libraries": {"<name>": {"kind", "id"}}}, WITHOUT keys. Keys live in the Windows Credential Manager under ``evalprog/elabftw/<name>``. The
lock-in measurement program stores its keys under ``lockinprogram/elabftw/<name>``; such a key is
used as a fallback, so a user set up there works here as well. The key of ``elabftw.json``
(the database sync) is the fallback for the entry "(sync key)".
"""

from __future__ import annotations

import json
import os
import sys

from evalprog.materials import USER_DIR

from . import elab

USERS_PATH = USER_DIR / "elab_users.json"
CRED_PREFIX = "evalprog/elabftw/"
LOCKIN_PREFIX = "lockinprogram/elabftw/"
SYNC_USER = "(sync key)"
CRED_TYPE_GENERIC, CRED_PERSIST_LOCAL_MACHINE = 1, 2


class Users:
    def __init__(self, path=USERS_PATH):
        self.path = path
        self.data = {"last": "", "users": []}
        try:
            if path.is_file():
                self.data.update(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")

    def names(self) -> list[str]:
        out = list(self.data.get("users") or [])
        if elab.is_configured(elab.load_config()):
            out.append(SYNC_USER)
        return out

    def add(self, name: str, key: str):
        store_key(name, key)
        if name not in self.data["users"]:
            self.data["users"].append(name)
        self.save()

    def remove(self, name: str):
        self.data["users"] = [u for u in self.data["users"] if u != name]
        delete_key(name)
        self.save()

    def library(self, name: str) -> dict | None:
        """Sample library entry {kind, id} of the lock-in program for ``name`` (set in the planner)."""
        return (self.data.get("libraries") or {}).get(name)

    def set_library(self, name: str, ref: dict | None):
        libs = self.data.setdefault("libraries", {})
        if ref:
            libs[name] = {"kind": ref["kind"], "id": int(ref["id"])}
        else:
            libs.pop(name, None)
        self.save()

    @property
    def last(self) -> str:
        return self.data.get("last") or ""

    @last.setter
    def last(self, name: str):
        self.data["last"] = name
        self.save()


# ------------------------------------------------------- credential manager
def _cred():
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class CREDENTIAL(ctypes.Structure):
        _fields_ = [("Flags", wintypes.DWORD), ("Type", wintypes.DWORD), ("TargetName", wintypes.LPWSTR),
                    ("Comment", wintypes.LPWSTR), ("LastWritten", wintypes.FILETIME),
                    ("CredentialBlobSize", wintypes.DWORD), ("CredentialBlob", ctypes.POINTER(ctypes.c_char)),
                    ("Persist", wintypes.DWORD), ("AttributeCount", wintypes.DWORD),
                    ("Attributes", ctypes.c_void_p), ("TargetAlias", wintypes.LPWSTR),
                    ("UserName", wintypes.LPWSTR)]

    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    adv.CredWriteW.argtypes = [ctypes.POINTER(CREDENTIAL), wintypes.DWORD]
    adv.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                              ctypes.POINTER(ctypes.POINTER(CREDENTIAL))]
    adv.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    adv.CredFree.argtypes = [ctypes.c_void_p]
    return ctypes, CREDENTIAL, adv


def store_key(user: str, key: str):
    c = _cred()
    if c is None:
        raise RuntimeError("The key store is only available on Windows (set ELABFTW_API_KEY instead).")
    ctypes, CREDENTIAL, adv = c
    blob = key.encode("utf-16-le")
    cr = CREDENTIAL()
    cr.Type = CRED_TYPE_GENERIC
    cr.TargetName = CRED_PREFIX + user
    cr.UserName = user
    cr.Comment = "elabFTW API key (Evaluation Program)"
    cr.CredentialBlobSize = len(blob)
    cr.CredentialBlob = ctypes.cast(ctypes.create_string_buffer(blob, len(blob)), ctypes.POINTER(ctypes.c_char))
    cr.Persist = CRED_PERSIST_LOCAL_MACHINE
    if not adv.CredWriteW(ctypes.byref(cr), 0):
        raise OSError(f"CredWrite failed (error {ctypes.get_last_error()})")


def _read(target: str) -> str:
    c = _cred()
    if c is None:
        return ""
    ctypes, CREDENTIAL, adv = c
    p = ctypes.POINTER(CREDENTIAL)()
    if not adv.CredReadW(target, CRED_TYPE_GENERIC, 0, ctypes.byref(p)):
        return ""
    try:
        cr = p.contents
        return ctypes.string_at(cr.CredentialBlob, cr.CredentialBlobSize).decode("utf-16-le")
    finally:
        adv.CredFree(p)


def load_key(user: str) -> str:
    if user == SYNC_USER:
        return elab.load_config().get("api_key", "")
    return _read(CRED_PREFIX + user) or _read(LOCKIN_PREFIX + user) or os.environ.get("ELABFTW_API_KEY", "")


def delete_key(user: str):
    c = _cred()
    if c is None:
        return
    ctypes, _, adv = c
    adv.CredDeleteW(CRED_PREFIX + user, CRED_TYPE_GENERIC, 0)


def client_for(user: str) -> elab.Client:
    """REST client of the instance in elabftw.json, with the key of ``user``."""
    cfg = dict(elab.load_config())
    if not cfg.get("url"):
        cfg["url"] = "https://elab.physik.uni-augsburg.de"
    cfg["api_key"] = load_key(user)
    if not cfg["api_key"]:
        raise RuntimeError(f"No API key stored for '{user}'.")
    return elab.Client(cfg)
