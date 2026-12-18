"""Check Phase 9 report, charts, presentation structure, and evidence links."""
from __future__ import annotations

import json
import importlib.util
import re
import sys
import types
import zipfile
from xml.etree import ElementTree
from pathlib import Path

import pypdfium2 as pdf
from docx import Document

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
summary = json.loads((DOCS / "data/windows_scaling_summary.json").read_text(encoding="utf-8"))
report = (DOCS / "FINAL_PROJECT_REPORT.md").read_text(encoding="utf-8")
assert summary["populations"] == [400, 2000, 8000]
assert summary["repeats"] == 5 and summary["seed"] == 7
assert summary["routing_policy"] == "static"
assert len(summary["results"]) == 21
assert all(row["all_histories_match_serial"] for row in summary["results"])

def row(mode: str, workers: int) -> dict:
    return next(r for r in summary["results"] if r["population"] == 8000 and r["mode"] == mode and r["workers"] == workers)

claims = [
    (row("openmp", 4), "0.386 s", "1.788 s", "4.82×", "1.23×"),
    (row("cuda", 1), "2.386 s", "6.165 s", "0.80×", "0.36×"),
    (row("mpi", 1), "0.550 s", "0.907 s", "3.72×", "2.63×"),
    (row("mpi", 2), "0.743 s", "1.273 s", "2.47×", "1.70×"),
    (row("mpi", 4), "0.782 s", "1.341 s", "2.40×", "1.65×"),
]
for data, sim, end, speed, end_speed in claims:
    assert f"{data['median_simulation_seconds']:.3f} s" == sim
    assert f"{data['median_end_to_end_seconds']:.3f} s" == end
    assert f"{data['speedup_vs_serial']:.2f}×" == speed
    assert f"{data['end_to_end_speedup_vs_serial']:.2f}×" == end_speed
    assert sim in report and end in report and speed in report and end_speed in report

for rel in [
    "FINAL_PROJECT_REPORT.docx", "FINAL_PROJECT_REPORT.pdf",
    "FINAL_PRESENTATION.pptx", "FINAL_PRESENTATION.pdf",
    "PHASE9_DEMO_GUIDE.md", "assets/final_scaling_dashboard.png",
    "assets/final_scaling_costs.png",
]:
    assert (DOCS / rel).is_file(), f"Missing deliverable: {rel}"

doc = Document(DOCS / "FINAL_PROJECT_REPORT.docx")
docx_text = "\n".join(p.text for p in doc.paragraphs)
docx_text += "\n" + "\n".join(cell.text for table in doc.tables for row_cells in table.rows for cell in row_cells.cells)
assert "FloodStride" in docx_text and "0.386 s" in docx_text and "WSL2" in docx_text
assert len(doc.inline_shapes) == 2
assert round(doc.sections[0].left_margin / 914400, 2) == 1.0
assert doc.styles["Normal"].font.name == "Times New Roman"
assert doc.styles["Normal"].font.size.pt == 12

report_pdf = pdf.PdfDocument(str(DOCS / "FINAL_PROJECT_REPORT.pdf"))
assert len(report_pdf) >= 5
report_pdf_text = "\n".join(report_pdf[i].get_textpage().get_text_range() for i in range(len(report_pdf)))
assert "0.386 s" in report_pdf_text and "Ubuntu 26.04 under WSL2" in report_pdf_text

deck_path = DOCS / "FINAL_PRESENTATION.pptx"
with zipfile.ZipFile(deck_path) as package:
    names = package.namelist()
    slide_count = len([name for name in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)])
    notes_count = len([name for name in names if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", name)])
    chart_count = len([name for name in names if re.fullmatch(r"ppt/slides/charts/chart\d+\.xml", name)])
    assert slide_count == 11
    assert notes_count == 11
    assert chart_count == 3
    for name in names:
        if re.fullmatch(r"ppt/notesSlides/notesSlide\d+\.xml", name):
            note = ElementTree.fromstring(package.read(name))
            visible_text = [element.text or "" for element in note.iter() if element.tag.endswith("}t")]
            assert "Sources" in visible_text, f"Missing source section in {name}"

receipt_path = ROOT / "results" / "phase9-build" / "FINAL_PRESENTATION.validation.json"
if receipt_path.exists():
    validation = json.loads(receipt_path.read_text(encoding="utf-8"))
    layout = validation["presentationLayout"]
    assert layout["finding_count"] == 0 and layout["slide_count"] == 11
    assert validation["nativeQuantitativeCharts"]["validatedSlideCount"] == 3

slides_pdf = pdf.PdfDocument(str(DOCS / "FINAL_PRESENTATION.pdf"))
assert len(slides_pdf) == 11

pending = not (DOCS / "PHASE8_CROSS_PLATFORM_REPORT.md").exists()
fixture_dir = ROOT / "results" / "phase9-review" / "phase8-mark-test"
fixture_dir.mkdir(parents=True, exist_ok=True)
fixture_readme = fixture_dir / "README.md"
fixture_plan = fixture_dir / "PROJECT_PLAN.md"
fixture_readme.write_text((ROOT / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
fixture_plan.write_text((DOCS / "PROJECT_PLAN.md").read_text(encoding="utf-8"), encoding="utf-8")
spec = importlib.util.spec_from_file_location("compare_platforms", ROOT / "scripts" / "compare_platforms.py")
sys.path.insert(0, str(ROOT / "scripts"))
matplotlib_stub = types.ModuleType("matplotlib")
matplotlib_stub.pyplot = types.ModuleType("matplotlib.pyplot")
sys.modules.setdefault("matplotlib", matplotlib_stub)
sys.modules.setdefault("matplotlib.pyplot", matplotlib_stub.pyplot)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.mark_phase_complete(
    {"os": {"distribution": {"pretty_name": "Ubuntu 26.04"},
            "release": "6.18.33.2-microsoft-standard-WSL2", "platform": "WSL2"}},
    plan_path=fixture_plan,
    readme_path=fixture_readme,
)
generated_readme = fixture_readme.read_text(encoding="utf-8")
generated_plan = fixture_plan.read_text(encoding="utf-8")
assert "Phase 9 release materials" in generated_readme
assert "FINAL_PRESENTATION.pptx" in generated_readme
assert "Phase 9 — Course report and release" in generated_plan
assert "Ubuntu 26.04 under WSL2" in generated_plan
print("PASS: benchmark claims match the saved Windows summary.")
print("PASS: report DOCX/PDF and 11-slide PPTX/PDF are present and readable.")
print("PASS: 11 slides have source notes; 3 native charts passed validation.")
print("PASS: Phase 8 completion updater preserves Phase 9 links and WSL2 scope.")
print("Phase 8 comparison report publication pending:", pending)

