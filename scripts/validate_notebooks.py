import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "experiment").rglob("*.ipynb"))


def validate_notebook(path: Path) -> None:
    try:
        notebook = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{path.relative_to(ROOT)} is not valid notebook JSON: {error}") from error

    if not isinstance(notebook, dict) or notebook.get("nbformat") != 4:
        raise ValueError(f"{path.relative_to(ROOT)} must use notebook format 4")

    cells = notebook.get("cells")
    if not isinstance(cells, list):
        raise ValueError(f"{path.relative_to(ROOT)} must contain a cells list")

    for index, cell in enumerate(cells):
        if not isinstance(cell, dict) or cell.get("cell_type") not in {"code", "markdown", "raw"}:
            raise ValueError(f"{path.relative_to(ROOT)} has an invalid cell at index {index}")
        source = cell.get("source")
        if isinstance(source, str):
            continue
        if not isinstance(source, list) or not all(isinstance(line, str) for line in source):
            raise ValueError(f"{path.relative_to(ROOT)} has invalid source in cell {index}")


def main() -> None:
    if not NOTEBOOKS:
        raise ValueError("No experiment notebooks were found")
    for notebook in NOTEBOOKS:
        validate_notebook(notebook)
    print(f"Validated {len(NOTEBOOKS)} notebooks.")


if __name__ == "__main__":
    main()
