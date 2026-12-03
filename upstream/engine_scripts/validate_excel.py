#!/usr/bin/env python3
"""Excel Formula, Data Alignment, and Spreadsheet Quality Validator.

Inspects .xlsx files for:
1. Formula Integrity & Syntax:
   - Explicit error literals (#REF!, #VALUE!, #DIV/0!, #NAME?, #N/A, #SPILL!).
   - Circular references (single-cell =B2+1 in B2 and range =SUM(B2:B6) in B6).
   - Cross-sheet reference awareness (avoids false-positive circular refs).
   - Unbalanced parentheses and unclosed string quotes.
   - Unbounded full-column references (e.g., A:A, A:Z).
   - Problematic IFERROR fallbacks (e.g., empty string "" in numeric columns).
2. Range & Calculation Coverage:
   - Summary formulas (SUM, AVERAGE, etc.) truncating preceding data rows.
3. Data Alignment & Type Safety:
   - Column homogeneity (100% single type; no string placeholders in numbers).
   - Numbers stored as text strings (e.g. '1000' or '$50.00').
   - Alignment rules (Numbers Right, Text Left, Statuses Center).
   - Leading/trailing whitespace in strings.
   - Unicode pseudo-graphic characters (e.g. █, ░, ◆, ■) in data cells.
4. Grid Usability & Layout:
   - Frozen header panes on data tables.
   - Empty sheets or zero-byte files.
   - Excessive column widths from title/merged cell leakage.
   - Unmerged wide title strings in multi-column tables.
5. Chart & Plot Layout:
   - Chart and plot collisions with active data cells.
   - Chart collisions with merged KPI cards or title blocks.
   - Chart margin buffers adjacent to data tables.
   - Missing charts/plots on multi-row analytical sheets.
"""

from collections.abc import Sequence
import dataclasses
import enum
import pathlib
import re
import sys
import types
import openpyxl
from openpyxl.utils.cell import coordinate_to_tuple
from openpyxl.utils.cell import get_column_letter

EXCEL_ERROR_CODES = types.MappingProxyType({
    "#REF!": "Broken cell reference (reference to deleted/shifted cell)",
    "#VALUE!": "Data type mismatch in calculation",
    "#N/A": "Value not available (lookup or match failed)",
    "#DIV/0!": "Division by zero",
    "#NAME?": "Unrecognized formula name or unquoted text",
    "#NULL!": "Invalid range intersection",
    "#NUM!": "Invalid numeric value in formula (overflow/domain error)",
    "#CALC!": "Calculation error in dynamic array or formula",
    "#SPILL!": "Spill range is not empty",
})

STATUS_TOKENS = frozenset({
    "DONE",
    "PENDING",
    "IN PROGRESS",
    "ACTIVE",
    "INACTIVE",
    "YES",
    "NO",
    "PASS",
    "FAIL",
    "APPROVED",
    "REJECTED",
    "OPEN",
    "CLOSED",
    "HIGH",
    "MEDIUM",
    "LOW",
})

# Regex to extract bounded ranges with optional sheet prefix:
# e.g., 'Sheet 1'!A1:A10, Data!B2:D5, A1:A10, $A$1:$A$10
RANGE_WITH_SHEET_REGEX = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_]+))!)?"
    r"(\$?[A-Za-z]{1,3}\$?[0-9]+:\$?[A-Za-z]{1,3}\$?[0-9]+)"
)

# Regex to extract single cell coordinates with optional sheet prefix:
# e.g., 'Sheet 1'!A1, Data!B2, A1, $A$1 (excluding range boundaries)
SINGLE_CELL_WITH_SHEET_REGEX = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_]+))!)?"
    r"(?<"
    r"![A-Za-z0-9_:])(\$?[A-Za-z]{1,3}\$?[0-9]+)(?![A-Za-z0-9_:])"
)

# Regex to detect full column ranges with optional sheet prefix
# e.g., A:A, Sheet1!B:Z
FULL_COL_WITH_SHEET_REGEX = re.compile(
    r"(?:(?:'([^']+)'|([A-Za-z0-9_]+))!)?"
    r"(\$?[A-Za-z]{1,3}):(\$?[A-Za-z]{1,3})"
)
FULL_COL_RANGE_REGEX = re.compile(r"(?:\$?[A-Za-z]{1,3}:\$?[A-Za-z]{1,3})")

# Regex to match double-quoted string literals in formulas (handles escaped "")
FORMULA_STRING_LITERAL_REGEX = re.compile(r'"(?:""|[^"])*"')

# Safety limits for large spreadsheets to prevent excessive memory usage
_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
_MAX_SAFE_ROW_COUNT = 100000
_MAX_SAFE_COL_COUNT = 1000

# Grid layout and visual quality thresholds
_FREEZE_PANES_MIN_ROWS = 10
_EXCESSIVE_COL_WIDTH_THRESHOLD = 45.0
_EXCESSIVE_COL_WIDTH_DELTA = 15.0
_UNMERGED_WIDE_TITLE_MIN_CHARS = 35

# Analytical summary sheet detection thresholds
_ANALYTICAL_SHEET_MIN_FORMULAS = 2
_ANALYTICAL_SHEET_MIN_NUMBERS = 4
_ANALYTICAL_SHEET_MIN_NON_EMPTY = 6


class Severity(enum.Enum):
  ERROR = "ERROR"
  WARNING = "WARNING"
  INFO = "INFO"


@dataclasses.dataclass
class ValidationIssue:
  severity: Severity
  sheet: str
  cell: str
  category: str
  message: str
  formula_or_value: str = ""


@dataclasses.dataclass
class SheetStats:
  name: str
  max_row: int
  max_col: int
  total_cells: int
  formula_cells: int
  numeric_cells: int
  text_cells: int
  empty_cells: int
  frozen_panes: str | None


def _clean_coordinate(coord_str: str) -> str:
  """Removes '$' from absolute coordinates (e.g. '$A$1' -> 'A1')."""
  return coord_str.replace("$", "").upper()


def _is_numeric_string(val: str) -> bool:
  """Checks if a string represents a pure number or percentage/currency."""
  if not isinstance(val, str):
    return False
  val = val.strip()
  if not val:
    return False
  cleaned = (
      val.replace("$", "")
      .replace("€", "")
      .replace("£", "")
      .replace(",", "")
      .replace("%", "")
      .strip()
  )
  try:
    float(cleaned)
    return True
  except ValueError:
    return False


def _check_formula_syntax(formula: str) -> str | None:
  """Basic syntax validation on formula strings."""
  if not formula.startswith("="):
    return None

  # Check unclosed double-quotes in string literals inside the formula
  # In Excel formulas, escaped quotes are represented as ""
  quote_count = formula.count('"')
  if quote_count % 2 != 0:
    return f"Unclosed or unbalanced string quotes in formula: {formula}"

  # Strip string literals before counting parentheses to avoid false positives
  # on formulas containing text with parens, e.g. =IF(A1=")", 1, 2)
  formula_no_strings = FORMULA_STRING_LITERAL_REGEX.sub("", formula)
  open_parens = formula_no_strings.count("(")
  close_parens = formula_no_strings.count(")")
  if open_parens != close_parens:
    return (
        f"Unbalanced parentheses: {open_parens} '(' vs {close_parens} ')' in"
        f" {formula}"
    )

  return None


def _check_circular_reference(
    cell_coord: str, formula: str, current_sheet: str
) -> bool:
  """Detects direct circular reference where cell is in its own formula."""
  clean_cell = _clean_coordinate(cell_coord)
  c_row, c_col = coordinate_to_tuple(clean_cell)

  # 1. Check range references (e.g., =SUM(B2:B6) in B6)
  for match in RANGE_WITH_SHEET_REGEX.finditer(formula):
    quoted_sheet, unquoted_sheet, rng = match.groups()
    ref_sheet = quoted_sheet or unquoted_sheet
    if ref_sheet and ref_sheet.strip().upper() != current_sheet.strip().upper():
      continue  # Reference is safely on an external sheet

    start_str, end_str = rng.split(":")
    start_c = _clean_coordinate(start_str)
    end_c = _clean_coordinate(end_str)

    start_row, start_col = coordinate_to_tuple(start_c)
    end_row, end_col = coordinate_to_tuple(end_c)

    min_row, max_row = min(start_row, end_row), max(start_row, end_row)
    min_col, max_col = min(start_col, end_col), max(start_col, end_col)

    if min_row <= c_row <= max_row and min_col <= c_col <= max_col:
      return True

  # 2. Check full-column references (e.g., =SUM(A:A) in A5)
  for match in FULL_COL_WITH_SHEET_REGEX.finditer(formula):
    quoted_sheet, unquoted_sheet, start_col, end_col = match.groups()
    ref_sheet = quoted_sheet or unquoted_sheet
    if ref_sheet and ref_sheet.strip().upper() != current_sheet.strip().upper():
      continue  # Reference is safely on an external sheet

    start_c = _clean_coordinate(start_col)
    end_c = _clean_coordinate(end_col)
    start_idx = coordinate_to_tuple(f"{start_c}1")[1]
    end_idx = coordinate_to_tuple(f"{end_c}1")[1]
    min_c, max_c = min(start_idx, end_idx), max(start_idx, end_idx)
    if min_c <= c_col <= max_c:
      return True

  # 3. Check single-cell references (e.g., =B2+1 in B2)
  # Strip range substrings first to avoid matching range endpoints
  formula_without_ranges = RANGE_WITH_SHEET_REGEX.sub("", formula)
  formula_without_ranges = FULL_COL_WITH_SHEET_REGEX.sub(
      "", formula_without_ranges
  )
  for match in SINGLE_CELL_WITH_SHEET_REGEX.finditer(formula_without_ranges):
    quoted_sheet, unquoted_sheet, cell_str = match.groups()
    ref_sheet = quoted_sheet or unquoted_sheet
    if ref_sheet and ref_sheet.strip().upper() != current_sheet.strip().upper():
      continue  # Reference is safely on an external sheet

    if _clean_coordinate(cell_str) == clean_cell:
      return True

  return False


def _check_summary_range_coverage(
    cell_coord: str, formula: str, max_data_row_in_col: int, current_sheet: str
) -> str | None:
  """Checks if summary formula truncates preceding data rows in column."""
  upper_f = formula.upper()
  if not any(
      fn in upper_f
      for fn in ("SUM(", "AVERAGE(", "COUNT(", "COUNTA(", "MAX(", "MIN(")
  ):
    return None

  clean_cell = _clean_coordinate(cell_coord)
  cell_row = int("".join(filter(str.isdigit, clean_cell)))
  cell_col = "".join(filter(str.isalpha, clean_cell))

  for match in RANGE_WITH_SHEET_REGEX.finditer(formula):
    quoted_sheet, unquoted_sheet, rng = match.groups()
    ref_sheet = quoted_sheet or unquoted_sheet
    if ref_sheet and ref_sheet.strip().upper() != current_sheet.strip().upper():
      continue  # External sheet ranges are not column summary truncations

    start_str, end_str = rng.split(":")
    start_c = _clean_coordinate(start_str)
    end_c = _clean_coordinate(end_str)

    start_col_letter = "".join(filter(str.isalpha, start_c))
    end_col_letter = "".join(filter(str.isalpha, end_c))

    if start_col_letter == cell_col and end_col_letter == cell_col:
      end_row = int("".join(filter(str.isdigit, end_c)))
      if end_row < cell_row - 1 and max_data_row_in_col >= cell_row - 1:
        return (
            f"Summary formula range {rng} terminates at row {end_row}, but"
            f" data exists up to row {max_data_row_in_col} (potential"
            " off-by-one or omitted rows)"
        )
  return None


def _extract_anchor_coordinate(item: object) -> tuple[int, int] | None:
  """Returns 1-based (row, col) anchor coordinate of a chart or image."""
  anchor = getattr(item, "anchor", None)
  if anchor is None:
    return None
  if isinstance(anchor, str):
    try:
      return coordinate_to_tuple(anchor)
    except (ValueError, TypeError):
      return None
  from_obj = getattr(anchor, "_from", None) or getattr(anchor, "from", None)
  if from_obj is not None:
    try:
      col = int(getattr(from_obj, "col", 0)) + 1
      row = int(getattr(from_obj, "row", 0)) + 1
      return (row, col)
    except (ValueError, TypeError):
      pass
  return None


def _get_item_display_name(item: object) -> str:
  """Returns user-friendly name for a chart or image object."""
  c_title = getattr(item, "title", None)
  if c_title is not None:
    if isinstance(c_title, str):
      return f"Chart '{c_title}'"
    text_val = getattr(c_title, "text", None)
    if text_val is not None and isinstance(text_val, str):
      return f"Chart '{text_val}'"
    return "Chart"
  if hasattr(item, "path"):
    return f"Image '{pathlib.Path(item.path).name}'"
  return "Chart"


def validate_workbook(
    file_path: pathlib.Path,
) -> tuple[list[ValidationIssue], list[SheetStats]]:
  """Validates an Excel workbook for formula correctness and cell health.

  Note on memory: Loads the workbook twice via openpyxl (data_only=False for
  raw formula syntax and data_only=True for evaluated cached values), which
  is standard for openpyxl inspect workflows.

  Args:
    file_path: Path to the .xlsx workbook file.

  Returns:
    A tuple of (issues, stats) containing validation issues and sheet stats.
  """
  issues: list[ValidationIssue] = []
  all_stats: list[SheetStats] = []

  if not file_path.exists():
    issues.append(
        ValidationIssue(
            severity=Severity.ERROR,
            sheet="",
            cell="",
            category="FILE_NOT_FOUND",
            message=f"File does not exist: {file_path}",
        )
    )
    return issues, all_stats

  file_size = file_path.stat().st_size
  if file_size == 0:
    issues.append(
        ValidationIssue(
            severity=Severity.ERROR,
            sheet="",
            cell="",
            category="EMPTY_FILE",
            message="Excel file is 0 bytes (empty file).",
        )
    )
    return issues, all_stats

  # Memory guard for very large spreadsheets (>50MB)
  if file_size > _MAX_FILE_SIZE_BYTES:
    issues.append(
        ValidationIssue(
            severity=Severity.WARNING,
            sheet="",
            cell="",
            category="LARGE_FILE_WARNING",
            message=(
                f"File size ({file_size / (1024*1024):.1f} MB) exceeds 50MB."
                " Memory usage during validation may be high."
            ),
        )
    )

  try:
    wb_formulas = openpyxl.load_workbook(str(file_path), data_only=False)
    wb_values = openpyxl.load_workbook(str(file_path), data_only=True)
  except Exception as e:  # pylint: disable=broad-exception-caught
    issues.append(
        ValidationIssue(
            severity=Severity.ERROR,
            sheet="",
            cell="",
            category="CORRUPTED_FILE",
            message=f"Failed to open workbook with openpyxl: {e}",
        )
    )
    return issues, all_stats

  for sheet_name in wb_formulas.sheetnames:
    ws_f = wb_formulas[sheet_name]
    ws_v = wb_values[sheet_name] if sheet_name in wb_values.sheetnames else None

    raw_max_row = ws_f.max_row or 0
    raw_max_col = ws_f.max_column or 0
    max_row = min(raw_max_row, _MAX_SAFE_ROW_COUNT)
    max_col = min(raw_max_col, _MAX_SAFE_COL_COUNT)
    freeze_pane = ws_f.freeze_panes

    stats = SheetStats(
        name=sheet_name,
        max_row=max_row,
        max_col=max_col,
        total_cells=0,
        formula_cells=0,
        numeric_cells=0,
        text_cells=0,
        empty_cells=0,
        frozen_panes=freeze_pane,
    )

    if raw_max_row > _MAX_SAFE_ROW_COUNT or raw_max_col > _MAX_SAFE_COL_COUNT:
      issues.append(
          ValidationIssue(
              severity=Severity.WARNING,
              sheet=sheet_name,
              cell="",
              category="LARGE_DIMENSIONS_WARNING",
              message=(
                  f"Sheet '{sheet_name}' dimension ({raw_max_row} rows x"
                  f" {raw_max_col} cols) exceeds safety limits (100k x 1k)."
                  " Validation was capped to prevent memory exhaustion."
              ),
          )
      )

    if (
        max_row == 0
        or max_col == 0
        or (max_row == 1 and max_col == 1 and ws_f.cell(1, 1).value is None)
    ):
      issues.append(
          ValidationIssue(
              severity=Severity.WARNING,
              sheet=sheet_name,
              cell="",
              category="EMPTY_SHEET",
              message=f"Sheet '{sheet_name}' appears to be empty.",
          )
      )
      all_stats.append(stats)
      continue

    # Grid Usability check: tables with > 10 rows should freeze header row
    if max_row > _FREEZE_PANES_MIN_ROWS and not freeze_pane:
      issues.append(
          ValidationIssue(
              severity=Severity.INFO,
              sheet=sheet_name,
              cell="",
              category="MISSING_FREEZE_PANES",
              message=(
                  f"Sheet '{sheet_name}' has {max_row} rows without frozen"
                  " header panes (consider freeze_panes='A2' for grid"
                  " usability)."
              ),
          )
      )

    # Track multi-column merged ranges to avoid false title auto-fit
    # measurements
    multi_col_merged_coords: set[tuple[int, int]] = set()
    merged_ranges_list: list[tuple[int, int, int, int, str]] = []
    for rng in ws_f.merged_cells.ranges:
      merged_ranges_list.append(
          (rng.min_row, rng.max_row, rng.min_col, rng.max_col, rng.coord)
      )
      if rng.min_col != rng.max_col:
        for r in range(rng.min_row, rng.max_row + 1):
          for c in range(rng.min_col, rng.max_col + 1):
            multi_col_merged_coords.add((r, c))

    # Find the maximum non-empty row per column
    col_max_data_rows: dict[int, int] = {}
    for col_idx in range(1, max_col + 1):
      last_row = 0
      for row_idx in range(1, max_row + 1):
        c_val = ws_f.cell(row=row_idx, column=col_idx).value
        if c_val is not None and str(c_val).strip():
          last_row = row_idx
      col_max_data_rows[col_idx] = last_row

    # Column-level type, alignment, and unmerged length tracking
    col_types: dict[int, list[str]] = {c: [] for c in range(1, max_col + 1)}
    col_cell_alignments: dict[int, list[tuple[str, str, str]]] = {
        c: [] for c in range(1, max_col + 1)
    }
    col_max_unmerged_lens: dict[int, int] = {
        c: 0 for c in range(1, max_col + 1)
    }
    non_empty_cells: set[tuple[int, int]] = set()

    for row_idx in range(1, max_row + 1):
      for col_idx in range(1, max_col + 1):
        cell_f = ws_f.cell(row=row_idx, column=col_idx)
        cell_v = ws_v.cell(row=row_idx, column=col_idx) if ws_v else None
        coord = cell_f.coordinate
        val_f = cell_f.value
        val_v = cell_v.value if cell_v else None

        stats.total_cells += 1

        if val_f is None:
          stats.empty_cells += 1
          continue

        non_empty_cells.add((row_idx, col_idx))

        # Track unmerged data text length (skipping row 1 and multi-col merged
        # cells)
        if row_idx > 1 and (row_idx, col_idx) not in multi_col_merged_coords:
          val_str = str(val_v if val_v is not None else val_f)
          if not val_str.startswith("="):
            col_max_unmerged_lens[col_idx] = max(
                col_max_unmerged_lens[col_idx], len(val_str)
            )

        # -------------------------------------------------------------
        # 1. Formula Checks
        # -------------------------------------------------------------
        is_formula = (cell_f.data_type == "f") or (
            isinstance(val_f, str) and val_f.startswith("=")
        )
        if is_formula:
          stats.formula_cells += 1
          formula_str = str(val_f)

          # Determine formula result type for alignment and column stats
          if isinstance(val_v, (int, float)):
            cell_type = "numeric"
            col_types[col_idx].append("numeric")
          elif isinstance(val_v, str):
            upper_v = val_v.strip().upper()
            if upper_v in STATUS_TOKENS:
              cell_type = "status"
              col_types[col_idx].append("status")
            elif _is_numeric_string(val_v):
              cell_type = "numeric"
              col_types[col_idx].append("numeric")
            else:
              cell_type = "text"
              col_types[col_idx].append("text")
          else:
            cell_type = "formula"

          # A. Formula Error code in formula text or cached value
          for err_code, err_desc in EXCEL_ERROR_CODES.items():
            if err_code in formula_str:
              issues.append(
                  ValidationIssue(
                      severity=Severity.ERROR,
                      sheet=sheet_name,
                      cell=coord,
                      category="FORMULA_ERROR_CODE",
                      message=(
                          f"Formula contains error literal '{err_code}'"
                          f" ({err_desc})"
                      ),
                      formula_or_value=formula_str,
                  )
              )
            if (
                val_v is not None
                and isinstance(val_v, str)
                and err_code == val_v.strip()
            ):
              issues.append(
                  ValidationIssue(
                      severity=Severity.ERROR,
                      sheet=sheet_name,
                      cell=coord,
                      category="EVALUATED_ERROR_CODE",
                      message=(
                          f"Evaluated/cached cell value is '{err_code}'"
                          f" ({err_desc})"
                      ),
                      formula_or_value=(
                          f"Formula: {formula_str} -> Result: {val_v}"
                      ),
                  )
              )

          # B. Syntax & Typo check
          syntax_err = _check_formula_syntax(formula_str)
          if syntax_err:
            issues.append(
                ValidationIssue(
                    severity=Severity.ERROR,
                    sheet=sheet_name,
                    cell=coord,
                    category="FORMULA_SYNTAX_ERROR",
                    message=syntax_err,
                    formula_or_value=formula_str,
                )
            )

          # C. Circular Reference check (single-cell and range)
          if _check_circular_reference(coord, formula_str, sheet_name):
            issues.append(
                ValidationIssue(
                    severity=Severity.ERROR,
                    sheet=sheet_name,
                    cell=coord,
                    category="CIRCULAR_REFERENCE",
                    message=(
                        f"Direct circular reference: cell {coord} is within its"
                        " own referenced range"
                    ),
                    formula_or_value=formula_str,
                )
            )

          # D. Summary Range Coverage Check (same-sheet aware)
          max_row_in_col = col_max_data_rows.get(col_idx, max_row)
          cov_warning = _check_summary_range_coverage(
              coord, formula_str, max_row_in_col, sheet_name
          )
          if cov_warning:
            issues.append(
                ValidationIssue(
                    severity=Severity.WARNING,
                    sheet=sheet_name,
                    cell=coord,
                    category="RANGE_COVERAGE_WARNING",
                    message=cov_warning,
                    formula_or_value=formula_str,
                )
            )

          # E. Anti-pattern: Full Column References (e.g. =SUM(A:A))
          if FULL_COL_RANGE_REGEX.search(formula_str):
            issues.append(
                ValidationIssue(
                    severity=Severity.WARNING,
                    sheet=sheet_name,
                    cell=coord,
                    category="UNBOUNDED_COLUMN_REFERENCE",
                    message=(
                        "Formula contains unbounded full-column reference"
                        " (causes high memory usage and potential calculation"
                        " lag)"
                    ),
                    formula_or_value=formula_str,
                )
            )

          # F. Anti-pattern: IFERROR with empty string in numeric column
          if (
              "IFERROR(" in formula_str.upper()
              and ',""' in formula_str.replace(" ", "")
          ):
            issues.append(
                ValidationIssue(
                    severity=Severity.WARNING,
                    sheet=sheet_name,
                    cell=coord,
                    category="IFERROR_STRING_FALLBACK",
                    message=(
                        'IFERROR uses empty string `""` fallback instead of'
                        " null or numeric default (can cause downstream SUM"
                        " type errors)"
                    ),
                    formula_or_value=formula_str,
                )
            )

        # -------------------------------------------------------------
        # 2. Data Alignment & Type Consistency
        # -------------------------------------------------------------
        else:
          cell_type = "text"
          if isinstance(val_f, (int, float)):
            stats.numeric_cells += 1
            cell_type = "numeric"
            col_types[col_idx].append("numeric")
          elif isinstance(val_f, str):
            stats.text_cells += 1
            if len(val_f) > len(val_f.strip()) and len(val_f.strip()) > 0:
              issues.append(
                  ValidationIssue(
                      severity=Severity.WARNING,
                      sheet=sheet_name,
                      cell=coord,
                      category="TRAILING_WHITESPACE",
                      message=(
                          f"Cell has leading/trailing whitespace: '{val_f}'"
                      ),
                      formula_or_value=val_f,
                  )
              )

            if row_idx > 1 and any("\u2500" <= ch <= "\u25ff" for ch in val_f):
              issues.append(
                  ValidationIssue(
                      severity=Severity.WARNING,
                      sheet=sheet_name,
                      cell=coord,
                      category="PSEUDO_GRAPHIC_CHARACTERS",
                      message=(
                          "Cell contains Unicode pseudo-graphic character"
                          f" '{val_f}'. Avoid using ASCII/Unicode block symbols"
                          " for Gantt charts or progress indicators; use solid"
                          " PatternFill background colors or DataBar rules"
                          " instead."
                      ),
                      formula_or_value=val_f,
                  )
              )

            if row_idx > 1 and _is_numeric_string(val_f):
              issues.append(
                  ValidationIssue(
                      severity=Severity.WARNING,
                      sheet=sheet_name,
                      cell=coord,
                      category="NUMBER_STORED_AS_TEXT",
                      message=(
                          f"Number stored as text string '{val_f}'. Formulas"
                          " like SUM() will ignore this cell unless converted"
                          " to a numeric type."
                      ),
                      formula_or_value=val_f,
                  )
              )
              cell_type = "numeric_as_text"
              col_types[col_idx].append("numeric_as_text")
            else:
              upper_val = val_f.strip().upper()
              if row_idx > 1 and upper_val in (
                  "TBD",
                  "N/A",
                  "-",
                  "--",
                  "NONE",
                  "NULL",
              ):
                cell_type = "placeholder_text"
                col_types[col_idx].append("placeholder_text")
              elif row_idx > 1 and upper_val in STATUS_TOKENS:
                cell_type = "status"
                col_types[col_idx].append("status")
              else:
                cell_type = "text"
                col_types[col_idx].append("text")

        align = cell_f.alignment
        h_align = align.horizontal if align and align.horizontal else "default"
        if row_idx > 1:
          col_cell_alignments[col_idx].append((coord, cell_type, h_align))

    # -------------------------------------------------------------
    # 3. Column-Level Checks (Homogeneity & Alignment Rules)
    # -------------------------------------------------------------
    for col_idx in range(1, max_col + 1):
      col_cell_types = col_types[col_idx]
      num_count = col_cell_types.count("numeric")
      text_count = col_cell_types.count("text")
      num_text_count = col_cell_types.count("numeric_as_text")
      placeholder_count = col_cell_types.count("placeholder_text")

      col_letter = get_column_letter(col_idx)

      # A. Column Homogeneity Check
      if num_count > 0 and (
          text_count > 0 or num_text_count > 0 or placeholder_count > 0
      ):
        if num_count >= (text_count + num_text_count + placeholder_count):
          issues.append(
              ValidationIssue(
                  severity=Severity.WARNING,
                  sheet=sheet_name,
                  cell=f"Col {col_letter}",
                  category="COLUMN_TYPE_HOMOGENEITY",
                  message=(
                      f"Column {col_letter} is predominantly numeric"
                      f" ({num_count} numbers), but contains"
                      f" {text_count + num_text_count + placeholder_count}"
                      " non-numeric string/placeholder cells in data rows."
                  ),
              )
          )

      # B. Alignment Standards Validation
      # Rules from Sheets Skills:
      # - Numbers: Right-aligned (default or explicit 'right')
      # - Text: Left-aligned (default or explicit 'left')
      # - Statuses: Center-aligned
      for coord, c_type, h_align in col_cell_alignments[col_idx]:
        if c_type in ("numeric", "numeric_as_text") and h_align == "left":
          issues.append(
              ValidationIssue(
                  severity=Severity.WARNING,
                  sheet=sheet_name,
                  cell=coord,
                  category="ALIGNMENT_MISMATCH",
                  message=(
                      f"Numeric cell {coord} is explicitly left-aligned"
                      " (numbers should be right-aligned for readability)."
                  ),
              )
          )
        elif c_type == "text" and h_align == "right":
          issues.append(
              ValidationIssue(
                  severity=Severity.WARNING,
                  sheet=sheet_name,
                  cell=coord,
                  category="ALIGNMENT_MISMATCH",
                  message=(
                      f"Text cell {coord} is explicitly right-aligned (text"
                      " should be left-aligned)."
                  ),
              )
          )
        elif c_type == "status" and h_align not in ("center", "default"):
          issues.append(
              ValidationIssue(
                  severity=Severity.INFO,
                  sheet=sheet_name,
                  cell=coord,
                  category="STATUS_ALIGNMENT_RECOMMENDATION",
                  message=(
                      f"Status token cell {coord} has alignment '{h_align}'"
                      " (status tokens like YES/NO, DONE are recommended to be"
                      " center-aligned)."
                  ),
              )
          )

      # C. Excessive Column Width Check (Title Leakage into Auto-fit)
      col_dim = ws_f.column_dimensions.get(col_letter)
      explicit_width = (
          col_dim.width if col_dim and col_dim.width is not None else None
      )
      max_unmerged_len = col_max_unmerged_lens[col_idx]

      if (
          explicit_width is not None
          and explicit_width > _EXCESSIVE_COL_WIDTH_THRESHOLD
      ):
        if max_unmerged_len > 0 and explicit_width > (
            max_unmerged_len + _EXCESSIVE_COL_WIDTH_DELTA
        ):
          issues.append(
              ValidationIssue(
                  severity=Severity.WARNING,
                  sheet=sheet_name,
                  cell=f"Col {col_letter}",
                  category="EXCESSIVE_COLUMN_WIDTH",
                  message=(
                      f"Column {col_letter} width ({explicit_width:.1f}) is"
                      " unusually wide compared to data cell contents (max"
                      f" data length: {max_unmerged_len}). This often happens"
                      " when auto-fitting column widths includes wide title or"
                      " merged cells, creating excessive dead whitespace."
                  ),
              )
          )

    # D. Unmerged Wide Title Check in Row 1/2
    if max_col >= 3:
      for r_idx in (1, 2):
        if r_idx <= max_row:
          for c_idx in range(1, max_col + 1):
            val_title = ws_f.cell(row=r_idx, column=c_idx).value
            if (
                val_title is not None
                and isinstance(val_title, str)
                and len(val_title) > _UNMERGED_WIDE_TITLE_MIN_CHARS
                and (r_idx, c_idx) not in multi_col_merged_coords
            ):
              coord_title = ws_f.cell(row=r_idx, column=c_idx).coordinate
              last_col_letter = get_column_letter(max_col)
              issues.append(
                  ValidationIssue(
                      severity=Severity.WARNING,
                      sheet=sheet_name,
                      cell=coord_title,
                      category="UNMERGED_WIDE_TITLE",
                      message=(
                          f"Title cell {coord_title} contains long text"
                          f" ({len(val_title)} chars) in a multi-column table"
                          f" ({max_col} cols) without being merged across"
                          " table columns (consider"
                          f" merge_cells('{coord_title}:"
                          f"{last_col_letter}{r_idx}'))."
                      ),
                      formula_or_value=val_title,
                  )
              )

    # E. Chart and Plot Placement & Margin Checks
    charts_and_images = list(getattr(ws_f, "_charts", [])) + list(
        getattr(ws_f, "_images", [])
    )

    min_data_row = min((r for r, _ in non_empty_cells), default=1)
    max_data_row = max((r for r, _ in non_empty_cells), default=1)
    max_data_col = max((c for _, c in non_empty_cells), default=1)

    for item in charts_and_images:
      anchor_pos = _extract_anchor_coordinate(item)
      if anchor_pos is None:
        continue
      c_row, c_col = anchor_pos
      cell_coord = f"{get_column_letter(c_col)}{c_row}"
      item_name = _get_item_display_name(item)

      # 1. Direct collision with non-empty data cells
      if (c_row, c_col) in non_empty_cells:
        issues.append(
            ValidationIssue(
                severity=Severity.WARNING,
                sheet=sheet_name,
                cell=cell_coord,
                category="CHART_COLLISION_DATA",
                message=(
                    f"{item_name} is anchored at {cell_coord}, which directly"
                    " overlaps non-empty data cells. Move the chart outside"
                    " the data table (e.g. to a side column or below the"
                    " table)."
                ),
                formula_or_value=str(ws_f.cell(row=c_row, column=c_col).value),
            )
        )
      else:
        # 2. Collision with merged ranges (e.g. KPI cards or title blocks)
        for min_r, max_r, min_c, max_c, rng_str in merged_ranges_list:
          if min_r <= c_row <= max_r and min_c <= c_col <= max_c:
            issues.append(
                ValidationIssue(
                    severity=Severity.WARNING,
                    sheet=sheet_name,
                    cell=cell_coord,
                    category="CHART_COLLISION_MERGED",
                    message=(
                        f"{item_name} is anchored at {cell_coord}, which"
                        f" collides with merged block {rng_str} (e.g. KPI card"
                        " or title header). Position charts in dedicated"
                        " layout areas."
                    ),
                )
            )
            break

      # 3. Insufficient side margin to table
      if (
          c_col == max_data_col + 1
          and min_data_row <= c_row <= max_data_row
          and (c_row, c_col) not in non_empty_cells
      ):
        spacer_col = get_column_letter(max_data_col + 1)
        target_col = get_column_letter(max_data_col + 2)
        table_col_str = get_column_letter(max_data_col)
        issues.append(
            ValidationIssue(
                severity=Severity.INFO,
                sheet=sheet_name,
                cell=cell_coord,
                category="CHART_INSUFFICIENT_MARGIN",
                message=(
                    f"{item_name} is anchored at {cell_coord} immediately"
                    f" adjacent to table column {table_col_str}. Consider"
                    f" leaving spacer column {spacer_col} empty and anchoring"
                    f" at column {target_col} for a cleaner visual margin."
                ),
            )
        )

      # 4. Side-by-side chart extending beyond title banner
      for min_r, max_r, _, max_c, rng_str in merged_ranges_list:
        if min_r == 1 and max_r <= 2 and c_col > max_c:
          banner_col = get_column_letter(max_c)
          issues.append(
              ValidationIssue(
                  severity=Severity.INFO,
                  sheet=sheet_name,
                  cell=cell_coord,
                  category="CHART_BEYOND_TITLE_BANNER",
                  message=(
                      f"{item_name} is anchored at column"
                      f" {get_column_letter(c_col)}, which extends beyond the"
                      f" merged title banner ({rng_str}, ending at column"
                      f" {banner_col}). Consider expanding the title banner to"
                      " cover the full width of the chart layout."
                  ),
              )
          )
          break

    # F. Missing Chart in Analytical Sheet Check
    is_operational_tracker = False
    for r in range(1, min(max_row + 1, 10)):
      for c in range(1, max_col + 1):
        cell_val = str(ws_f.cell(row=r, column=c).value or "").strip().upper()
        if cell_val in (
            "STATUS",
            "OWNER",
            "PRIORITY",
            "ASSIGNEE",
            "MILESTONE",
            "TASK",
            "PHASE",
        ):
          is_operational_tracker = True
          break
      if is_operational_tracker:
        break

    if (
        stats.formula_cells >= _ANALYTICAL_SHEET_MIN_FORMULAS
        and stats.numeric_cells >= _ANALYTICAL_SHEET_MIN_NUMBERS
        and len(non_empty_cells) >= _ANALYTICAL_SHEET_MIN_NON_EMPTY
        and not charts_and_images
        and not is_operational_tracker
    ):
      issues.append(
          ValidationIssue(
              severity=Severity.INFO,
              sheet=sheet_name,
              cell="Sheet",
              category="NO_CHARTS_IN_ANALYTICAL_SHEET",
              message=(
                  f"Sheet '{sheet_name}' contains an analytical dataset"
                  f" ({stats.numeric_cells} numbers, {stats.formula_cells}"
                  " formulas) but has no embedded charts or plots. Consider"
                  " adding a BarChart or LineChart to visualize trends."
              ),
          )
      )

    all_stats.append(stats)

  wb_formulas.close()
  wb_values.close()
  return issues, all_stats


def print_report(
    file_path: pathlib.Path,
    issues: list[ValidationIssue],
    stats: list[SheetStats],
    strict: bool = False,
) -> int:
  """Prints formatted summary and issues report, returns exit code."""
  print("\n" + "=" * 70)
  print(f"📊 EXCEL VALIDATION REPORT: {file_path.name}")
  print("=" * 70)

  print("\n--- Sheet Overview ---")
  for s in stats:
    fp_str = f" | FreezePanes: {s.frozen_panes}" if s.frozen_panes else ""
    print(
        f"  • Sheet: '{s.name}' | Dimensions: {s.max_row} rows x {s.max_col}"
        f" cols | Formulas: {s.formula_cells} | Numbers: {s.numeric_cells} |"
        f" Text: {s.text_cells}{fp_str}"
    )

  errors = [i for i in issues if i.severity == Severity.ERROR]
  warnings = [i for i in issues if i.severity == Severity.WARNING]
  infos = [i for i in issues if i.severity == Severity.INFO]

  print("\n--- Issues Summary ---")
  print(f"  ❌ Errors:   {len(errors)}")
  print(f"  ⚠️ Warnings: {len(warnings)}")
  print(f"  ℹ️ Info:     {len(infos)}")

  if errors:
    print("\n❌ CRITICAL ERRORS:")
    for idx, err in enumerate(errors, 1):
      if err.cell:
        loc = f"[{err.sheet}!{err.cell}]"
      elif err.sheet:
        loc = f"[{err.sheet}]"
      else:
        loc = ""
      print(f"  {idx}. {loc} ({err.category}): {err.message}")
      if err.formula_or_value:
        print(f"     Content: {err.formula_or_value}")

  if warnings:
    print("\n⚠️ WARNINGS & QUALITY RECOMMENDATIONS:")
    for idx, warn in enumerate(warnings, 1):
      if warn.cell:
        loc = f"[{warn.sheet}!{warn.cell}]"
      elif warn.sheet:
        loc = f"[{warn.sheet}]"
      else:
        loc = ""
      print(f"  {idx}. {loc} ({warn.category}): {warn.message}")
      if warn.formula_or_value:
        print(f"     Content: {warn.formula_or_value}")

  if not errors and not warnings:
    print("\n✅ All formulas and data alignments passed validation!")

  print("=" * 70 + "\n")

  if errors:
    return 1
  if strict and warnings:
    return 1
  return 0


def main(argv: Sequence[str]) -> None:
  if len(argv) < 2:
    print(
        "Usage (run from the conversation directory where skills/ is located):"
        " python3 skills/excel-processing/scripts/validate_excel.py"
        " <path_to_excel_file.xlsx> [--strict]"
    )
    sys.exit(1)

  target_path = pathlib.Path(argv[1]).resolve()
  strict_mode = "--strict" in argv

  issues, stats = validate_workbook(target_path)
  exit_code = print_report(target_path, issues, stats, strict=strict_mode)
  if exit_code != 0:
    sys.exit(exit_code)


if __name__ == "__main__":
  main(sys.argv)
