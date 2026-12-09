"""Проверить проект и обновить архив для сдачи."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

SUBMISSION = Path(__file__).resolve().parent
ROOT = SUBMISSION.parent
NAME = "gas-condensation-m9a"
INCLUDED_PATTERNS = (
    "README.md",
    "requirements.txt",
    "gas_condensation/*.py",
    "tests/test_*.py",
    "report/build.sh",
    "report/report.tex",
    "report/report.pdf",
    "report/figures/*.png",
)


def main() -> None:
    files = []
    for pattern in INCLUDED_PATTERNS:
        matches = [path for path in ROOT.glob(pattern) if path.is_file()]
        if not matches:
            raise SystemExit(f"Не найдены файлы по пути {pattern}")
        files.extend(matches)

    with (ROOT / "report/report.pdf").open("rb") as report:
        if report.read(5) != b"%PDF-":
            raise SystemExit("Соберите PDF командой sh report/build.sh")
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"],
                   cwd=ROOT, check=True)

    archive = SUBMISSION / f"{NAME}.zip"
    with TemporaryDirectory(dir=SUBMISSION) as temp_dir:
        staged = Path(temp_dir) / archive.name
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as output:
            for path in sorted(files):
                output.write(path, Path(NAME) / path.relative_to(ROOT))
        with ZipFile(staged) as output:
            damaged = output.testzip()
            if damaged is not None:
                raise SystemExit(f"Не удалось проверить файл в архиве: {damaged}")
        staged.replace(archive)
    print(archive.relative_to(ROOT))


if __name__ == "__main__":
    main()
