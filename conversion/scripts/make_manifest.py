#!/usr/bin/env python3
"""Write a manifest (path, bytes, sha256) for a converted package dir.

Same schema shape as the A1 anchor package's manifest.json so the
harness can pin/verify any candidate package the same way.
Usage: make_manifest.py <package-dir> --candidate A2 --model <hf-id>
       --latent 32 --bits 6   (extra flags are recorded, not interpreted)
"""
import hashlib, json, os, sys

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    args = sys.argv[1:]
    root = args[0]
    meta = {}
    it = iter(args[1:])
    for a in it:
        if a.startswith("--"):
            meta[a[2:]] = next(it)
    files = []
    for dirpath, _dirs, names in os.walk(root):
        for name in sorted(names):
            p = os.path.join(dirpath, name)
            files.append({
                "path": os.path.relpath(p, root),
                "bytes": os.path.getsize(p),
                "sha256": sha256(p),
            })
    files.sort(key=lambda f: f["path"])
    out = {
        "schemaVersion": 1,
        "modelVersion": "exp01",
        "meta": meta,
        "totalBytes": sum(f["bytes"] for f in files),
        "files": files,
    }
    json.dump(out, sys.stdout, indent=2)
    print()

if __name__ == "__main__":
    main()
