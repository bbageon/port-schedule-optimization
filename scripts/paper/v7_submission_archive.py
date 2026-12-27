"""Build the anonymous J-KICS source ZIP without changing the working files."""

from argparse import ArgumentParser
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile


MEMBERS = (
    "manuscript.tex",
    "JKICS.cls",
    "references.bib",
    "latexmkrc",
    "figures/evaluation-design.tex",
    "figures/held-out-summary.tex",
    "figures/method-validation.tex",
    "figures/optimizer-comparison.tex",
    "figures/policy-learning.tex",
    "figures/quay-workload.tex",
    "figures/quay-workload.pdf",
    "figures/terminal-layout.pdf",
    "figures/time-intervals.tex",
    "figures/truck-entries.tex",
    "figures/truck-entries.pdf",
    "figures/update-distance.tex",
    "figures/work-types.tex",
    "figures/yard-block.tex",
    "figures/yard-block.pdf",
    "figures/terminal-plan.tex",
)
INTERNAL = re.compile(
    rb"YR-\d+|fix list \d+|docs/paper/|scripts/paper/|\.claude/|[A-Z]:[\\/]Users[\\/]|/home/",
    re.I,
)


def source_bytes(source: Path, name: str) -> bytes:
    data = (source / name).read_bytes()
    if name.endswith((".tex", ".bib")):
        # Only drop full comment lines. Preserve \%, inline % and TeX line joins.
        data = b"".join(
            line for line in data.splitlines(keepends=True)
            if not re.match(rb"^[ \t]*%[ \t]*[^\s%]", line)
        )
    if INTERNAL.search(data):
        raise ValueError(f"Internal project information in {name}")
    return data


def build(source: Path, output: Path) -> None:
    # Explicit list excludes unrelated figures, backups and build output.
    contents = {name: source_bytes(source, name) for name in MEMBERS}
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(name, data)
    with ZipFile(output) as archive:
        if archive.testzip() or archive.namelist() != list(MEMBERS):
            raise ValueError("Invalid submission archive")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output .zip path")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "docs/paper/v7/english",
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".zip":
        parser.error("output must be a .zip file")
    build(args.source, args.output)
