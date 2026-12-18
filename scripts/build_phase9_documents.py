"""Build the final Phase 9 report DOCX and PDF from its Markdown source."""
from __future__ import annotations

import re
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "FINAL_PROJECT_REPORT.md"
DOCX = ROOT / "docs" / "FINAL_PROJECT_REPORT.docx"
PDF = ROOT / "docs" / "FINAL_PROJECT_REPORT.pdf"


def visible(text: str) -> str:
    text = re.sub(r"!?\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    return text.replace("**", "").replace("*", "")


def blocks():
    lines = SRC.read_text(encoding="utf-8").splitlines()
    result = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("!["):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            if m:
                result.append(("image", m.group(1), m.group(2)))
            i += 1
        elif line.startswith("|"):
            table = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [visible(x.strip()) for x in lines[i].strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", x) for x in cells):
                    table.append(cells)
                i += 1
            result.append(("table", table))
        elif line.startswith("    "):
            code = []
            while i < len(lines) and lines[i].startswith("    "):
                code.append(lines[i][4:])
                i += 1
            result.append(("code", "\n".join(code)))
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            result.append(("heading", level, visible(line[level:].strip())))
            i += 1
        elif re.match(r"^[-*] ", line):
            items = []
            while i < len(lines) and re.match(r"^[-*] ", lines[i]):
                items.append(visible(lines[i][2:]))
                i += 1
            result.append(("list", items))
        elif re.match(r"^\d+\. ", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\. ", lines[i]):
                items.append(visible(re.sub(r"^\d+\. ", "", lines[i])))
                i += 1
            result.append(("number", items))
        else:
            para = [line.strip()]
            i += 1
            while i < len(lines) and lines[i].strip() and not (
                lines[i].startswith(("#", "|", "![", "    "))
                or re.match(r"^[-*] ", lines[i])
                or re.match(r"^\d+\. ", lines[i])
            ):
                para.append(lines[i].strip())
                i += 1
            result.append(("para", " ".join(para)))
    return result


def build_docx(content):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.top_margin = sec.bottom_margin = sec.left_margin = sec.right_margin = Inches(1)
    doc.styles["Normal"].font.name = "Times New Roman"
    doc.styles["Normal"].font.size = Pt(12)
    doc.styles["Normal"].paragraph_format.space_after = Pt(7)
    for name, size, color in [
        ("Title", 22, "15324B"), ("Heading 1", 16, "15324B"),
        ("Heading 2", 13, "2878B5"),
    ]:
        style = doc.styles[name]
        style.font.name, style.font.size = "Times New Roman", Pt(size)
        style.font.bold, style.font.color.rgb = True, RGBColor.from_string(color)
        style.paragraph_format.keep_with_next = True
    for item in content:
        kind = item[0]
        if kind == "heading":
            _, level, value = item
            style = "Title" if level == 1 else ("Heading 1" if level == 2 else "Heading 2")
            p = doc.add_paragraph(style=style)
            if level == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run(value)
        elif kind == "para":
            doc.add_paragraph(item[1])
        elif kind in ("list", "number"):
            style = "List Bullet" if kind == "list" else "List Number"
            for value in item[1]:
                doc.add_paragraph(value, style=style)
        elif kind == "code":
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            run = p.add_run(item[1])
            run.font.name, run.font.size = "Consolas", Pt(9)
        elif kind == "image":
            image_path = (SRC.parent / item[2]).resolve()
            if image_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.add_run().add_picture(str(image_path), width=Inches(6.3))
                caption = doc.add_paragraph(item[1])
                caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
                caption.runs[0].italic = True
                caption.runs[0].font.size = Pt(9)
        elif kind == "table":
            rows = item[1]
            if rows:
                table = doc.add_table(rows=len(rows), cols=len(rows[0]))
                table.style = "Table Grid"
                for r, row in enumerate(rows):
                    for c, value in enumerate(row):
                        cell = table.cell(r, c)
                        cell.text = value
                        for p in cell.paragraphs:
                            p.paragraph_format.space_after = Pt(1)
                            for run in p.runs:
                                run.font.name, run.font.size = "Times New Roman", Pt(8.5)
                                if r == 0:
                                    run.bold = True
                doc.add_paragraph()
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("FloodStride | PDC course project").font.size = Pt(9)
    doc.save(DOCX)


def build_pdf(content):
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    font_regular = "Times-Roman"
    font_bold = "Times-Bold"
    regular_path = Path("C:/Windows/Fonts/times.ttf")
    bold_path = Path("C:/Windows/Fonts/timesbd.ttf")
    if regular_path.exists() and bold_path.exists():
        pdfmetrics.registerFont(TTFont("TNR", str(regular_path)))
        pdfmetrics.registerFont(TTFont("TNR-Bold", str(bold_path)))
        font_regular, font_bold = "TNR", "TNR-Bold"
    base = getSampleStyleSheet()
    title = ParagraphStyle("ReportTitle", parent=base["Title"], fontName=font_bold,
        fontSize=21, leading=25, textColor=colors.HexColor("#15324B"), spaceAfter=8)
    h1 = ParagraphStyle("H1x", parent=base["Heading1"], fontName=font_bold,
        fontSize=15, leading=18, textColor=colors.HexColor("#15324B"),
        spaceBefore=13, spaceAfter=5, keepWithNext=True)
    h2 = ParagraphStyle("H2x", parent=base["Heading2"], fontName=font_bold,
        fontSize=12, leading=15, textColor=colors.HexColor("#2878B5"),
        spaceBefore=9, spaceAfter=4, keepWithNext=True)
    body = ParagraphStyle("Bodyx", parent=base["BodyText"], fontName=font_regular,
        fontSize=10.5, leading=14, spaceAfter=7)
    list_style = ParagraphStyle("Listx", parent=body, leftIndent=16, firstLineIndent=-9, spaceAfter=4)
    code_style = ParagraphStyle("Codex", parent=body, fontName="Courier",
        fontSize=9.5, leading=12, leftIndent=14, spaceAfter=5)
    caption = ParagraphStyle("Captionx", parent=body, fontSize=9, leading=11,
        alignment=1, spaceAfter=9)
    story = []
    def para(txt, style):
        safe = escape(txt).replace("&amp;times;", "×")
        safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
        return Paragraph(safe, style)
    for item in content:
        kind = item[0]
        if kind == "heading":
            _, level, value = item
            story.append(para(value, title if level == 1 else (h1 if level == 2 else h2)))
        elif kind == "para":
            story.append(para(item[1], body))
        elif kind in ("list", "number"):
            for n, value in enumerate(item[1], 1):
                marker = f"{n}." if kind == "number" else "•"
                story.append(para(f"{marker} {value}", list_style))
        elif kind == "code":
            story.append(Paragraph(escape(item[1]).replace("\n", "<br/>"), code_style))
        elif kind == "image":
            image_path = (SRC.parent / item[2]).resolve()
            if image_path.exists():
                img = Image(str(image_path))
                ratio = min((6.3 * inch) / img.imageWidth, (4.3 * inch) / img.imageHeight)
                img.drawWidth, img.drawHeight = img.imageWidth * ratio, img.imageHeight * ratio
                story.extend([img, para(item[1], caption)])
        elif kind == "table" and item[1]:
            rows = item[1]
            data = [[Paragraph(escape(v), body) for v in row] for row in rows]
            table = Table(data, colWidths=[6.5 * inch / len(rows[0])] * len(rows[0]), repeatRows=1)
            table.setStyle(TableStyle([
                ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#15324B")),
                ("TEXTCOLOR", (0,0), (-1,0), colors.white),
                ("GRID", (0,0), (-1,-1), 0.4, colors.HexColor("#A7B4BF")),
                ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
                ("FONTSIZE", (0,0), (-1,-1), 8),
                ("LEFTPADDING", (0,0), (-1,-1), 4),
                ("RIGHTPADDING", (0,0), (-1,-1), 4),
                ("TOPPADDING", (0,0), (-1,-1), 4),
                ("BOTTOMPADDING", (0,0), (-1,-1), 4),
            ]))
            story.extend([table, Spacer(1, 7)])
    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont(font_regular, 9)
        canvas.setFillColor(colors.HexColor("#52606D"))
        canvas.drawCentredString(letter[0] / 2, 0.55 * inch, f"FloodStride | Page {document.page}")
        canvas.restoreState()
    pdf = SimpleDocTemplate(str(PDF), pagesize=letter, leftMargin=inch,
        rightMargin=inch, topMargin=0.8*inch, bottomMargin=0.8*inch,
        title="FloodStride: Parallel Urban Evacuation Simulator")
    pdf.build(story, onFirstPage=footer, onLaterPages=footer)


def main():
    content = blocks()
    build_docx(content)
    build_pdf(content)
    print(f"DOCX: {DOCX}")
    print(f"PDF: {PDF}")


if __name__ == "__main__":
    main()


