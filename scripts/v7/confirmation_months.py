"""YR-332-ca step 3: reserve never-used month seeds for the final confirmation ([[YR-332-d]]).

Candidates follow the month seeds used so far (training 12104101, development test 12204201) and are taken in this
order; the first three whose month seed and 30 day seeds (seed + 1,000 x (day + 1), as `plan_month` makes them) appear
nowhere in the repository's uncompressed text files are reserved. Only the seeds are fixed here: the inputs are built
when YR-332-d is pre-registered, with the generator adopted then. Reserved seeds are not used for development,
diagnosis, model selection or previews.

  python scripts/v7/confirmation_months.py     writes outputs/reports/yr332_month_data_audit/confirmation-months/registry.json
"""
import hashlib
import json
from pathlib import Path
import re
import subprocess

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/reports/yr332_month_data_audit/confirmation-months"
CANDIDATES = (12304301, 12404401, 12504501, 12604601, 12704701)
RESERVE = 3
USED_MONTHS = {"bh month": 9400777, "training month": 12104101, "development test month": 12204201}
N_DAYS, DAY_STEP = 30, 1000
ROOTS = ("src", "scripts", ".claude", "docs", "outputs", "build")
SUFFIXES = {".json", ".jsonl", ".py", ".md", ".csv", ".yaml", ".yml", ".txt", ".log"}
MAX_BYTES = 20 * 2 ** 20
# Whole integers only: digits of a decimal number ("102637647.12431401", "12525501.47") are not seeds.
NUMBER = re.compile(rb"(?<![0-9])(?<![0-9]\.)[0-9]{7,9}(?![0-9])(?!\.[0-9])")


def day_seeds(seed):
    return [seed + DAY_STEP * (i + 1) for i in range(N_DAYS)]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scan(targets):
    hits, files, size, skipped = {}, 0, 0, 0
    own = {OUT / "registry.json", Path(__file__).resolve()}
    paths = [p for root in ROOTS for p in (REPO / root).rglob("*") if p.suffix in SUFFIXES and p.is_file()]
    paths += [p for p in REPO.glob("*.md") if p.is_file()]
    for p in paths:
        if p.resolve() in own:
            continue
        n = p.stat().st_size
        if n > MAX_BYTES:
            skipped += 1
            continue
        found = {int(m) for m in NUMBER.findall(p.read_bytes())} & targets
        for value in found:
            hits.setdefault(value, []).append(p.relative_to(REPO).as_posix())
        files, size = files + 1, size + n
    return hits, files, size, skipped


def main():
    used_days = {s for seed in USED_MONTHS.values() for s in (seed, *day_seeds(seed))}
    seeds = {c: {c, *day_seeds(c)} for c in CANDIDATES}
    hits, files, size, skipped = scan(set().union(*seeds.values()))
    rows, reserved = [], []
    for c in CANDIDATES:
        clash = sorted(seeds[c] & used_days)
        found = {v: hits[v] for v in sorted(seeds[c]) if v in hits}
        free = not clash and not found
        if free and len(reserved) < RESERVE:
            reserved.append(c)
        rows.append(dict(seed=c, day_seeds=[min(day_seeds(c)), max(day_seeds(c))], free=free,
                         overlaps_used_months=clash, found_in_files=found, reserved=c in reserved))
    if len(reserved) < RESERVE:
        raise ValueError("Not enough free candidates")
    code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    registry = dict(task="YR-332-ca step 3", purpose="final confirmation months of YR-332-d only",
                    reserved=reserved, rule="first three free candidates in the listed order",
                    use=["YR-332-d final judgment only", "inputs are built at YR-332-d pre-registration with the generator adopted then",
                         "never for development, diagnosis, model selection or previews"],
                    candidates=rows, used_months=USED_MONTHS,
                    scan=dict(roots=list(ROOTS) + ["*.md at the root"], suffixes=sorted(SUFFIXES), max_bytes=MAX_BYTES,
                              files=files, bytes=size, skipped_larger=skipped, compressed_files="not scanned"),
                    code=code, script_sha256=file_sha256(Path(__file__)))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "registry.json"
    path.write_text(json.dumps(registry, indent=1) + "\n", encoding="utf8", newline="\n")
    print(path.relative_to(REPO).as_posix(), file_sha256(path), "reserved", reserved,
          f"scanned {files} files / {size / 2 ** 20:.0f} MB, skipped {skipped}")
    for r in rows:
        print(r["seed"], "free" if r["free"] else "used", r["found_in_files"] or "", r["overlaps_used_months"] or "")


if __name__ == "__main__":
    main()
