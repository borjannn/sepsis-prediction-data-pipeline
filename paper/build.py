"""Build the paper (PDF and DOCX) and the slides: `make paper`.

Tables marked `::: {.table-from name="x"}` are generated from reports/tables, so they cannot
drift from the results. Needs pandoc >= 3.1 and typst; both are looked up on PATH, or in the
folder given by SEPSIS_DOC_TOOLS.
"""

import os
import re
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import polars as pl
from lxml import etree

PAPER = Path(__file__).resolve().parent
ROOT = PAPER.parent
BUILD = PAPER / "build"


def tool(name: str) -> str:
    found = shutil.which(name, path=os.environ.get("SEPSIS_DOC_TOOLS")) or shutil.which(name)
    if not found:
        sys.exit(f"{name} not found. Install it, or set SEPSIS_DOC_TOOLS to its folder.")
    return found


def read(name: str) -> pl.DataFrame:
    return pl.read_csv(ROOT / f"reports/tables/{name}.csv", infer_schema_length=None)


def num(x: float | None, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}".replace("-", "−")


def interval(r: dict, name: str) -> str:
    return f"{num(r[name])} ({num(r[name + '_low'])}–{num(r[name + '_high'])})"


def pipe(header: list[str], rows: list[list[str]], widths: list[int]) -> str:
    """Pipe table; the widths set the relative column widths. First column left, others right."""
    rule = ["-" * w + ":" if i else ":" + "-" * w for i, w in enumerate(widths)]
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, rule, *rows])


def table_hospitals() -> str:
    rows = [[r["characteristic"], r["A"], r["B"]] for r in read("eda_hospitals").to_dicts()]
    for r in rows:
        if r[0] == "Patients":
            r[1:] = [f"{int(v):,}" for v in r[1:]]
    return pipe(["", "Hospital A", "Hospital B"], rows, [44, 20, 20])


def table_recovery() -> str:
    t = read("simulation_recovery").filter(scenario="correct")
    names = {"x1": "Feature 1 (varies in time)", "x2": "Feature 2 (varies in time)", "age": "Age"}
    rows = [
        [names.get(r["term"], f"Baseline {r['term']}"), num(r["truth"], 2),
         num(r["mean_estimate"]), f"{num(r['bias_pct'], 1)}%", f"{100 * r['coverage']:.1f}%"]
        for r in t.to_dicts()
    ]  # fmt: skip
    return pipe(["Coefficient", "Truth", "Mean estimate", "Bias", "Coverage"], rows,
                [34, 12, 16, 12, 14])  # fmt: skip


BREAKAGE = {
    "clipped": "Extreme values clipped at the 1st and 99th percentile",
    "after_event_as_0": "Hours after the event kept, with outcome 0",
    "after_event_as_1": "Hours after the event kept, with outcome 1 (like the raw label)",
    "shifted_ahead": "Features taken from the next hour",
    "hidden_differences": "Patients differ in a way the model does not see",
    "sparse_measurements": "Feature measured in 15% of hours and carried forward",
}


def table_breakage() -> str:
    t = {r["scenario"]: r for r in read("simulation_recovery").filter(term="x1").to_dicts()}
    rows = [
        [text, f"{num(t[k]['bias_pct'], 0)}%", f"{100 * t[k]['coverage']:.0f}%"]
        for k, text in BREAKAGE.items()
    ]
    return pipe(["What we did", "Error in coefficient", "Coverage"], rows, [56, 18, 12])


MODELS = ("sirs", "hour_rule", "logit_time", "logit_vm_notime", "logit_values", "logit_vm",
          "hazard_values", "hazard_vm", "lgbm_vm", "lgbm_all")  # fmt: skip


def model_rows(names: tuple[str, ...]) -> list[dict]:
    rows = {r["model"]: r for r in read("test_models").to_dicts()}
    return [rows[n] for n in names]


def table_models() -> str:
    rows = [
        [r["label"], interval(r, "auroc"), interval(r, "auroc_same_hour"), num(r["auprc"]),
         num(r["calibration_slope"], 2), interval(r, "utility")]
        for r in model_rows(MODELS)
    ]  # fmt: skip
    return pipe(["Model", "AUROC", "Same-hour AUROC", "AUPRC", "Slope", "Utility"], rows,
                [31, 22, 22, 8, 7, 22])  # fmt: skip


def table_alarms() -> str:
    def pct(x: float) -> str:
        return f"{100 * x:.0f}%"

    rows = [
        [r["label"], pct(r["septic_alarm_before_onset"]), pct(r["septic_too_early"]),
         pct(r["septic_in_reward_window"]), pct(r["septic_never"]),
         pct(r["nonseptic_ever_alarmed"]), num(r["false_alarm_hours_per_patient_day"], 1)]
        for r in model_rows(("sirs", "hour_rule", "logit_vm", "hazard_vm", "lgbm_vm", "lgbm_all"))
    ]  # fmt: skip
    head = ["Model", "Septic: alarm before onset", "Too early", "In rewarded window", "Never",
            "Not septic: ever alarmed", "False alarm hours per patient-day"]  # fmt: skip
    return pipe(head, rows, [30, 14, 11, 13, 10, 13, 15])


def expand(text: str) -> str:
    """Insert generated tables and replace @fig-… and @tbl-… with numbers."""

    def generated(m: re.Match) -> str:
        return f"{globals()['table_' + m['name']]()}\n\n: {m['caption']}"

    text = re.sub(
        r'::: \{\.table-from name="(?P<name>\w+)"\}\nTable: (?P<caption>.+)\n:::', generated, text
    )
    for kind in ("fig", "tbl"):
        for i, label in enumerate(re.findall(rf"\{{#({kind}-[\w-]+)", text), 1):
            text = re.sub(rf"@{label}\b", str(i), text)
    missing = re.findall(r"@(?:fig|tbl)-[\w-]+", text)
    if missing:
        sys.exit(f"Unknown references: {missing}")
    return text


def rewrite_zip(source: Path, target: Path, change: dict[str, Callable[[bytes], bytes]]) -> None:
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as new:
        for name in old.namelist():
            data = old.read(name)
            new.writestr(name, change[name](data) if name in change else data)


def table_text(xml: bytes) -> bytes:
    """Give paragraphs inside tables the small "Table Text" style."""
    return re.sub(
        rb"<w:tbl>.*?</w:tbl>",
        lambda m: m[0].replace(b'"Compact"', b'"TableText"'),
        xml,
        flags=re.S,
    )


def word_styles() -> Path:
    """Pandoc's default Word template with A4 pages, Arial and small text in tables."""
    template, target = BUILD / "default.docx", BUILD / "reference.docx"
    with template.open("wb") as f:
        subprocess.run([tool("pandoc"), "--print-default-data-file", "reference.docx"],
                       check=True, stdout=f)  # fmt: skip
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

    def styles(xml: bytes) -> bytes:
        root = etree.fromstring(xml)
        for fonts in root.iter(f"{w}rFonts"):
            if fonts.get(f"{w}ascii") not in ("Consolas", "Courier New"):
                fonts.attrib.clear()
                for script in ("ascii", "hAnsi", "cs", "eastAsia"):
                    fonts.set(f"{w}{script}", "Arial")
        sizes = {
            "TableText": "15",
            "Compact": "20",
            "BodyText": "20",
            "TableCaption": "18",
            "ImageCaption": "18",
        }
        # Pandoc uses "Compact" for list items and table cells; tables get their own copy.
        compact = next(e for e in root.iter(f"{w}style") if e.get(f"{w}styleId") == "Compact")
        cells = deepcopy(compact)
        cells.set(f"{w}styleId", "TableText")
        cells.find(f"{w}name").set(f"{w}val", "Table Text")
        compact.addnext(cells)
        for style in root.iter(f"{w}style"):
            if (size := sizes.get(style.get(f"{w}styleId"))) is None:
                continue
            run = style.find(f"{w}rPr")
            if run is None:
                run = etree.SubElement(style, f"{w}rPr")
            for tag in ("sz", "szCs"):
                for old in run.findall(f"{w}{tag}"):
                    run.remove(old)
                etree.SubElement(run, f"{w}{tag}").set(f"{w}val", size)
        return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)

    def page(xml: bytes) -> bytes:
        root = etree.fromstring(xml)
        section = next(root.iter(f"{w}sectPr"))
        for tag in ("pgSz", "pgMar"):
            for old in section.findall(f"{w}{tag}"):
                section.remove(old)
        margin = "1080"  # twentieths of a point, 1.9 cm
        size = etree.SubElement(section, f"{w}pgSz")
        size.set(f"{w}w", "11906")
        size.set(f"{w}h", "16838")
        edges = etree.SubElement(section, f"{w}pgMar")
        for side in ("top", "right", "bottom", "left"):
            edges.set(f"{w}{side}", margin)
        for side in ("header", "footer"):
            edges.set(f"{w}{side}", "720")
        edges.set(f"{w}gutter", "0")
        return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)

    change = {"word/styles.xml": styles, "word/document.xml": page}
    rewrite_zip(template, target, change)
    return target


def main() -> None:
    BUILD.mkdir(exist_ok=True)
    source = BUILD / "paper.md"
    source.write_text(expand((PAPER / "paper.md").read_text()))
    common = [tool("pandoc"), str(source), "--citeproc", "--number-sections", "--standalone",
              f"--bibliography={PAPER / 'references.yaml'}",
              f"--resource-path={ROOT / 'reports/figures'}"]  # fmt: skip
    typ = BUILD / "paper.typ"
    subprocess.run([*common, f"--include-in-header={PAPER / 'style.typ'}", "-o", str(typ)],
                   check=True, cwd=ROOT)  # fmt: skip
    # Typst looks up "/…" from --root, so the figures are used where they are.
    typ.write_text(re.sub(r'image\("(?!/)', 'image("/reports/figures/', typ.read_text()))
    subprocess.run([tool("typst"), "compile", "--root", str(ROOT), str(typ),
                    str(PAPER / "paper.pdf")], check=True)  # fmt: skip
    raw = BUILD / "paper.docx"
    subprocess.run([*common, "-t", "docx+native_numbering", f"--reference-doc={word_styles()}",
                    "-o", str(raw)], check=True, cwd=ROOT)  # fmt: skip
    rewrite_zip(raw, PAPER / "paper.docx", {"word/document.xml": table_text})
    print("paper/paper.pdf and paper/paper.docx written")
    if (PAPER / "slides.py").exists():
        subprocess.run([sys.executable, str(PAPER / "slides.py")], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
