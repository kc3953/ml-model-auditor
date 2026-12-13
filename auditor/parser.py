"""Turn an uploaded .ipynb/.py (and optional .csv) into data. Nothing here executes user code."""
from __future__ import annotations

import ast
import io
import re
import warnings
from dataclasses import dataclass, field

import nbformat
import pandas as pd

MAX_CODE_BYTES = 2 * 1024 * 1024
MAX_CSV_BYTES = 20 * 1024 * 1024
MAX_CSV_ROWS = 100_000
MAX_OUTPUT_CHARS = 4_000


class UploadError(ValueError):
    """A problem with the upload that is safe to show to the user."""


@dataclass
class Unit:
    """One code cell, or the whole file for a .py upload."""

    cell: int | None  # 1-based position among ALL notebook cells; None for scripts
    source: str
    tree: ast.Module | None = None
    output: str = ""

    def loc(self, line: int) -> str:
        return f"line {line}" if self.cell is None else f"Cell {self.cell}, line {line}"

    def line(self, n: int) -> str:
        lines = self.source.splitlines()
        return lines[n - 1].strip() if 0 < n <= len(lines) else ""


@dataclass
class ParsedPipeline:
    filename: str
    units: list[Unit]
    markdown: list[tuple[int, str]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    @property
    def is_notebook(self) -> bool:
        return self.filename.lower().endswith(".ipynb")

    @property
    def code(self) -> str:
        return "\n".join(u.source for u in self.units)

    def listing(self) -> str:
        """Source with the same location labels the tools use in their evidence."""
        items: list[tuple[int, str]] = [(c, f"[Cell {c} markdown]\n{t}") for c, t in self.markdown]
        for u in self.units:
            head = "" if u.cell is None else f"[Cell {u.cell} code]\n"
            body = "\n".join(f"{i:>3}| {s}" for i, s in enumerate(u.source.splitlines(), 1))
            out = f"\n[Cell {u.cell} saved output]\n{u.output}" if u.output else ""
            items.append((u.cell or 0, head + body + out))
        return "\n\n".join(t for _, t in sorted(items, key=lambda x: x[0]))


def _parse(source: str) -> ast.Module:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # e.g. invalid escape sequences in user code
        return ast.parse(source)


def _parse_cell(source: str) -> ast.Module:
    try:
        return _parse(source)
    except SyntaxError:
        return _parse(_strip_magics(source))


def _strip_magics(source: str) -> str:
    """Blank out IPython-only lines, keeping line numbers stable."""
    lines = source.splitlines()
    first = next((s for s in lines if s.strip()), "")
    if first.startswith("%%") and not re.match(r"%%(time|timeit|capture)\b", first):
        return "\n".join("" for _ in lines)  # %%bash, %%html, ... is not Python
    return "\n".join(
        s[: len(s) - len(s.lstrip())] + "pass" if re.match(r"\s*[%!?]", s) or re.match(r"^[\w.]+\?{1,2}$", s) else s
        for s in lines
    )


def _outputs(cell) -> str:
    parts = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            text = out.get("text", "")
        elif out.get("output_type") in ("execute_result", "display_data"):
            text = out.get("data", {}).get("text/plain", "")
        else:
            continue
        parts.append("".join(text) if isinstance(text, list) else str(text))
    text = "\n".join(parts).strip()
    # Keep the tail: final epochs and summary metrics are printed last.
    return text if len(text) <= MAX_OUTPUT_CHARS else "[...output truncated...]\n" + text[-MAX_OUTPUT_CHARS:]


def parse_pipeline(filename: str, data: bytes) -> ParsedPipeline:
    name = filename.lower()
    if not name.endswith((".ipynb", ".py")):
        raise UploadError("Please upload a .ipynb notebook or a .py script.")
    if len(data) > MAX_CODE_BYTES:
        raise UploadError(
            f"The file is larger than {MAX_CODE_BYTES // 2**20} MB. Clearing image outputs usually fixes this."
        )
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise UploadError("The file is not UTF-8 text.") from e

    if name.endswith(".py"):
        try:
            unit = Unit(None, text, _parse(text))
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
            where = f" at line {e.lineno}" if isinstance(e, SyntaxError) and e.lineno else ""
            raise UploadError(f"The script is not valid Python 3 (syntax error{where}).") from e
        if not unit.tree.body:
            raise UploadError("The script contains no code.")
        return ParsedPipeline(filename, [unit], limitations=["Scripts carry no saved outputs, so results were not visible."])

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nb = nbformat.reads(text, as_version=4)
        cells = list(nb.cells)
    except Exception as e:  # nbformat raises many types for malformed input
        raise UploadError("The file is not a valid Jupyter notebook.") from e

    parsed = ParsedPipeline(filename, [])
    for i, cell in enumerate(cells, 1):
        if cell.get("cell_type") == "markdown":
            parsed.markdown.append((i, cell.source))
        elif cell.get("cell_type") == "code" and cell.source.strip():
            unit = Unit(i, cell.source, output=_outputs(cell))
            try:
                unit.tree = _parse_cell(cell.source)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                parsed.limitations.append(f"Cell {i} could not be parsed as Python, so static checks skipped it.")
            parsed.units.append(unit)
    if not parsed.units:
        raise UploadError("The notebook contains no code cells.")
    if not any(u.output for u in parsed.units):
        parsed.limitations.append("The notebook has no saved outputs, so results were not visible.")
    counts = [c.get("execution_count") for c in cells if c.get("cell_type") == "code" and c.get("execution_count")]
    if counts != sorted(counts):
        parsed.limitations.append("Cells were executed out of order; the audit assumes top-to-bottom order.")
    return parsed


def parse_csv(data: bytes) -> tuple[pd.DataFrame, list[str]]:
    if len(data) > MAX_CSV_BYTES:
        raise UploadError(f"The CSV is larger than {MAX_CSV_BYTES // 2**20} MB. Upload a sample instead.")
    try:
        df = pd.read_csv(io.BytesIO(data), nrows=MAX_CSV_ROWS + 1)
    except Exception as e:
        raise UploadError("The CSV could not be read. Check that it is comma-separated UTF-8 text.") from e
    if df.empty or df.shape[1] < 2:
        raise UploadError("The CSV needs at least two columns and one row.")
    df.columns = [str(c) for c in df.columns]
    if len(df) > MAX_CSV_ROWS:
        return df.iloc[:MAX_CSV_ROWS], [f"Only the first {MAX_CSV_ROWS:,} CSV rows were inspected."]
    return df, []
