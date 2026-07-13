"""Record official asset metadata for before/after non-mutation checks."""

import hashlib
import json
import sys
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    out = Path(sys.argv[1])
    assets = {}
    for rel in ("runs", "eval", "bc_data", "sim2real/outputs"):
        base = root / rel
        files = []
        if base.exists():
            for path in sorted(p for p in base.rglob("*") if p.is_file()):
                files.append({"path": str(path.relative_to(root)), "size": path.stat().st_size, "sha256": digest(path)})
        assets[rel] = files
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(assets, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"snapshot: {out}")


if __name__ == "__main__":
    main()
