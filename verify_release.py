"""Verify all files listed in the release's SHA-256 manifest."""

from pathlib import Path
import hashlib
import json

def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "MANIFEST.json").read_text())
    failures = []
    for name, expected in manifest["sha256"].items():
        path = root / name
        if (not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            failures.append(name)
    if failures:
        raise SystemExit("Release verification failed: " + ", ".join(failures))
    print(f"Verified {len(manifest['sha256'])} release files.")

if __name__ == "__main__":
    main()
