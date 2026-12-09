"""연구 입력 자료의 SHA-256 목록(2026-12-09 사용자 "나머지 4~8번도 진행해요", 지난 S&P 500 프로젝트 교훈 8번).

왜: Yahoo 수정 주가는 다시 받으면 바뀌고(지난 프로젝트 측정: 26,328개 중 18,177개), 1e-7 흔들림이 동점 순위를 뒤집었다.
GBRC 연구는 캐시를 코드로 다시 만들므로, 다시 돌릴 때 다른 자료를 썼는지 알 수 없었다(해시를 남긴 연구 폴더는 107개 중 26개).

쓰는 법(새 연구부터, AGENTS.md 연구 보고 규칙 '입력 자료'):
    from gbrc import manifest
    m = manifest.write(FOLDER / "inputs_manifest.json", [CACHE / "sip_5Min.parquet", ...], provider="Alpaca SIP 5분봉")
    # 보고서 머리에 manifest.sha12(m)를 적는다. 다시 돌릴 때 manifest.verify(FOLDER / "inputs_manifest.json")가 다르면 멈춘다.
명령: py -m gbrc.manifest write <목록.json> <파일...> [--provider 출처] / py -m gbrc.manifest verify <목록.json>
목록 파일은 자료가 Git 제외여도 커밋한다.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ManifestMismatch(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rows(path: Path) -> int | None:
    suffix = path.suffix.lower()
    try:
        if suffix == ".parquet":
            import pyarrow.parquet as pq
            return int(pq.ParquetFile(path).metadata.num_rows)
        if suffix in (".csv", ".jsonl", ".txt", ".tsv"):
            with path.open("rb") as f:
                return sum(1 for _ in f)
    except Exception:
        return None
    return None


def _rel(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def build(paths, provider: str = "", fetched_at: str | None = None) -> dict:
    entries = []
    for p in sorted({Path(x).resolve() for x in paths}):
        if not p.is_file():
            raise FileNotFoundError(p)
        entries.append({"path": _rel(p), "bytes": p.stat().st_size, "rows": _rows(p), "sha256": _sha256(p)})
    combined = hashlib.sha256("\n".join(f"{e['path']} {e['sha256']}" for e in entries).encode()).hexdigest()
    return {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "provider": provider,
            "fetched_at": fetched_at, "files": entries, "combined_sha256": combined}


def sha12(manifest: dict) -> str:
    return manifest["combined_sha256"][:12]


def write(out: Path, paths, provider: str = "", fetched_at: str | None = None) -> dict:
    m = build(paths, provider, fetched_at)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return m


def verify(manifest_path: Path, root: Path = ROOT) -> dict:
    """목록과 지금 파일이 같은지. 다르면 ManifestMismatch(바뀐·없는 파일 목록)."""
    m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    problems = []
    for e in m["files"]:
        p = Path(e["path"])
        p = p if p.is_absolute() else root / p
        if not p.is_file():
            problems.append(f"없음: {e['path']}")
        elif _sha256(p) != e["sha256"]:
            problems.append(f"내용 바뀜: {e['path']}")
    if problems:
        raise ManifestMismatch(f"입력 자료가 목록({sha12(m)})과 다릅니다 — " + "; ".join(problems))
    return m


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="py -m gbrc.manifest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("out")
    w.add_argument("paths", nargs="+")
    w.add_argument("--provider", default="")
    v = sub.add_parser("verify")
    v.add_argument("manifest")
    a = ap.parse_args(argv)
    if a.cmd == "write":
        print(sha12(write(Path(a.out), a.paths, a.provider)))
        return 0
    try:
        print("ok", sha12(verify(Path(a.manifest))))
        return 0
    except ManifestMismatch as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
