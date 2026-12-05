"""Проверить и упаковать проект для сдачи: python -m report.package."""

from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
NAME = "gas-condensation-m9a"
INCLUDED_PATTERNS = (
    "gas_condensation/*.py",
    "tests/*.py",
    "report/__init__.py",
    "report/build_report.py",
    "report/report.pdf",
    "README.md",
    "requirements.txt",
    "requirements-report.txt",
)


def main() -> None:
    report = ROOT / "report" / "report.pdf"
    if not report.is_file():
        raise SystemExit("Сначала соберите отчёт: python -m report.build_report")
    with report.open("rb") as file:
        if file.read(5) != b"%PDF-":
            raise SystemExit("Не удалось прочитать PDF-отчёт")
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                   cwd=ROOT, check=True)
    files = []
    for pattern in INCLUDED_PATTERNS:
        matches = [path for path in ROOT.glob(pattern) if path.is_file()]
        if not matches:
            raise SystemExit(f"Нет файлов для архива по шаблону {pattern}")
        files.extend(matches)
    archive = ROOT / "submission" / f"{NAME}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
        for path in sorted(files):
            output.write(path, Path(NAME) / path.relative_to(ROOT))
    with ZipFile(archive) as output:
        if output.testzip() is not None:
            raise SystemExit("Проверка архива не пройдена")
    print(f"Архив: {archive.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
