"""Excel and PowerPoint jobs, each run in its own process with a time limit, so that a stuck Office window cannot stop a run.

    python office_com.py recalc <workbook> <cells.json>     recalculate, save, and write the value of each listed cell to cells.json
    python office_com.py pdf <deck.pptx> <deck.pdf>         save a deck as PDF
    python office_com.py png <deck.pptx> <folder>           save every slide as a picture (used to look at a deck)
    python office_com.py word <file.docx> <file.pdf>        save a Word file as PDF (used to look at it); the number of pages goes to <file.pdf>.pages"""
import json
import subprocess
import sys
from pathlib import Path


def call(job, *args, timeout=180):
    """(True, '') if the job worked, otherwise (False, reason)."""
    if sys.platform != "win32":
        return False, "Microsoft Office is not available on this computer"
    try:
        p = subprocess.run([sys.executable, "-X", "utf8", str(Path(__file__).resolve()), job, *map(str, args)], capture_output=True, text=True, encoding="utf8", timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"Office did not finish within {timeout} seconds"
    return p.returncode == 0, (p.stderr or p.stdout).strip().splitlines()[-1][:200] if p.returncode else ""


def _recalc(book, cells):
    import win32com.client as w32
    want = json.load(open(cells, encoding="utf8"))
    xl = w32.DispatchEx("Excel.Application")
    try:
        xl.Visible, xl.DisplayAlerts = False, False
        wb = xl.Workbooks.Open(str(Path(book).resolve()))
        xl.CalculateFull()
        out = [[s, c, wb.Worksheets(s).Range(c).Value] for s, c, _ in want]
        wb.Save()
        wb.Close(False)
        json.dump(out, open(cells, "w", encoding="utf8"))
    finally:
        xl.Quit()


def _slides(deck, target, fmt):
    import win32com.client as w32
    pp = w32.DispatchEx("PowerPoint.Application")
    n0 = pp.Presentations.Count
    pr = pp.Presentations.Open(str(Path(deck).resolve()), ReadOnly=True, Untitled=False, WithWindow=False)
    try:
        if fmt == "pdf":
            pr.SaveAs(str(Path(target).resolve()), 32)
        else:
            Path(target).mkdir(parents=True, exist_ok=True)
            for i in range(1, pr.Slides.Count + 1):
                pr.Slides(i).Export(str(Path(target).resolve() / f"slide_{i:02d}.png"), "PNG", 1600, 900)
    finally:
        pr.Close()
        if n0 == 0:  # leave PowerPoint open if the user has a deck open
            pp.Quit()


def _word(doc, pdf):
    import win32com.client as w32
    wd = w32.DispatchEx("Word.Application")
    try:
        wd.Visible, wd.DisplayAlerts = False, 0
        d = wd.Documents.Open(str(Path(doc).resolve()), ReadOnly=True)
        n = d.ComputeStatistics(2)
        d.ExportAsFixedFormat(str(Path(pdf).resolve()), 17)
        d.Close(False)
        Path(str(pdf) + ".pages").write_text(str(n))
    finally:
        wd.Quit()


if __name__ == "__main__":
    job, a, b = sys.argv[1:4]
    _recalc(a, b) if job == "recalc" else _word(a, b) if job == "word" else _slides(a, b, job)
