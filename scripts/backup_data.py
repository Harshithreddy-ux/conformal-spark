"""Back up data/ outside the workspace with SHA-256 checksums and verify every copied file."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def backup_directory(src_dir: Path, backup_root: Path) -> Path:
    if not src_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: {src_dir}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest_dir = backup_root / f"bd04-data-{stamp}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    checksum_lines: list[str] = []
    copied = 0
    for src_file in sorted(p for p in src_dir.rglob("*") if p.is_file()):
        rel = src_file.relative_to(src_dir)
        # Skip ephemeral Derby lock/log files
        if rel.name.endswith(".lck"):
            continue
        dst_file = dest_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        src_hash = sha256_file(src_file)
        dst_hash = sha256_file(dst_file)
        if src_hash != dst_hash:
            raise RuntimeError(f"Checksum mismatch after copying {rel}: {src_hash} != {dst_hash}")
        checksum_lines.append(f"{dst_hash}  {rel.as_posix()}")
        copied += 1

    manifest = dest_dir / "SHA256SUMS.txt"
    manifest.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(f"Backed up {copied} file(s) to {dest_dir}")
    print(f"Verified SHA-256 checksums written to {manifest}")
    return dest_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backup data/ outside workspace with SHA-256 checksums")
    parser.add_argument("--src", type=Path, default=Path("data"))
    parser.add_argument("--dest-root", type=Path, default=Path(r"C:\bd04-data-backups"))
    args = parser.parse_args(argv)
    backup_directory(args.src, args.dest_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
