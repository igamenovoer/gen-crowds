# Persist minimal canonical JSON v1 and verify cross-platform SHA-256 fingerprints

Status: accepted

`NavScene.save(path)` writes only minimal canonical inputs in schema version 1 (`schema_version`, `units`, `frame`, `surfaces`, `portals`, `bottlenecks`, `places`, and `fingerprint`), and `NavScene.load(path)` always recompiles BVHs, manifold adjacency, normals, and edge/vertex clearances deterministically through `NavSceneBuilder`. `NavScene.fingerprint` is computed as SHA-256 over canonical sorted-key compact UTF-8 JSON of the payload (excluding `fingerprint`) with floats normalized (`-0.0 -> 0.0`, rounded to `1e-9` m). `NavScene.load(path, verify_fingerprint=True)` verifies the stored fingerprint by default and raises `ValueError` on mismatch, allowing an explicit `verify_fingerprint=False` opt-out for hand-edited files.

## Considered Options

- **Informational fingerprint using raw IEEE-754 float repr without load verification:** Rejected because minor cross-platform float formatting differences can alter hashes and corrupted files would load silently.
- **Serialize derived clearance and normal tables alongside canonical inputs:** Rejected because it bloats files, couples schema v1 to internal derived structures, and allows stale clearances after manual edits.

## Consequences

- `.navscene.json` files stay compact, human-readable (pretty-printed on disk), diffable, and impossible to desync from compiled BVH/clearance data.
- Identical canonical scenes yield identical SHA-256 fingerprints across `linux-64`, `linux-aarch64`, `osx-64`, `osx-arm64`, and `win-64`.
- Corrupted or tampered scene files fail fast on `NavScene.load` unless the caller explicitly passes `verify_fingerprint=False`.
