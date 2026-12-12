# Shared sample database (chair drive)

## Where it is

* Default when sharing: `<archive root>\_evalprog_database\evalprog.sqlite`, stored as UNC path
  (`\\cfs-smb.rz.uni-augsburg.de\exp6-m\LUS\...`) so the drive letter does not matter.
* Chosen once at the first start of this version ("Sample database" dialog; "Later" keeps the local
  file and asks again), and any time in the Database tab → *Database location (shared / this computer) …*.
* `$EVALPROG_DB` still overrides everything (tests, special setups).

## Moving an existing database

* A dated backup goes to `~/.evaluation_program/backups/` first. The local file is never changed.
* Target missing: checked copy (integrity + row counts) under a temporary name, then renamed into
  place in one step. Nobody can open a half-copied file.
* Target exists: never overwritten. Optionally the samples and measurements it lacks are added
  (*merge*). Existing values are kept, only empty fields are filled, and identical measurements
  (same sample, technique, file, label and save time) are skipped, so merging twice adds nothing.

## Several computers at the same time

* One SQLite file in rollback-journal mode (WAL does not work over SMB), `synchronous=FULL`.
* Every write also takes `evalprog.sqlite.writelock` (created atomically with `O_EXCL`; holds
  user@PC). It is held only for one write (one measurement, one sample edit, one elabFTW entry),
  so people do not block each other. Others wait up to 30 s, then get "being written by X". A lock
  older than 5 min (crash, lost network) is broken.
* Sample edits use optimistic checking. If someone else changed the sample while the dialog was open,
  the user is asked whether to overwrite. `samples.updated_by` and `measurements.saved_by` record who did it.
* Other people's changes are noticed via `PRAGMA data_version` (background thread, every 20 s).
  The Database tab reloads only when visible, which keeps the 0.5 s reload. Read pages stay
  cached (`cache_size` 128 MB), so an unchanged file is not fetched again.
* elabFTW sync: `elab_last_sync` lives in the shared file, so one sync a day covers everyone. A claim
  (`elab_sync_running`) keeps two computers from syncing at once.
* A newer table layout (`schema_version`) than the program knows opens read-only ("update the program").

## Drive not reachable

* Each computer keeps a read-only copy (`~/.evaluation_program/shared_cache/`, refreshed every 2 h).
* Without the drive, the program opens that copy read-only. Saved measurements go to a local
  outbox and are added automatically when the drive is back. The outbox file is then kept as
  `outbox_…_added_<time>.sqlite`. Other edits are refused with a clear message.
* Once a day the first program to open the database writes `backups\evalprog_<date>.sqlite` next
  to it. The last 14 are kept (about 26 MB each now).

## Limits

* Older program versions do not know the lock file, so everybody should update.
* Edits to the same sample within the same second are not detected (1 s time resolution).
