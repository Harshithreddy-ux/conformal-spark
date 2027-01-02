"""Export docs/final_report.md to a neatly formatted Final_BD04.docx with embedded figures & block diagram."""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "docs" / "final_report.md"
OUT_DOCX = ROOT / "Final_BD04.docx"

NAVY = RGBColor(0x1E, 0x3A, 0x8A)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=55, bottom=55, left=80, right=80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _add_inline_runs(para, text: str, base_size: float = 10.0, base_color: RGBColor = DARK) -> None:
    # Clean simple LaTeX tokens into readable Unicode for Word
    clean = (
        text.replace("$K = 50$", "K = 50")
        .replace("$K = 10, 20$", "K = 10, 20")
        .replace("$K = 10$", "K = 10")
        .replace("$K = 5$", "K = 5")
        .replace("$K = 0$", "K = 0")
        .replace("$K = -1$", "K = -1")
        .replace("$K \\in \\{5, 10, 20\\}$", "K ∈ {5, 10, 20}")
        .replace("$M = 5$", "M = 5")
        .replace("$T = 30$", "T = 30")
        .replace("$R^2$", "R²")
        .replace("$R^2 = +0.150$", "R² = +0.150")
        .replace("$R^2 = 0.867$", "R² = 0.867")
        .replace("$R^2 = -0.062$", "R² = -0.062")
        .replace("$R^2 = -0.006$", "R² = -0.006")
        .replace("$\\ge 90\\%$", "≥ 90%")
        .replace("$\\ln(\\text{latency\\_s})$", "ln(latency_s)")
        .replace("$E_i = \\max(q_{05,i} - y_i, y_i - q_{95,i})$", "Eᵢ = max(q05ᵢ − yᵢ, yᵢ − q95ᵢ)")
        .replace("$\\hat{Q}$", "Q̂")
        .replace("$\\max(\\hat{Q}_{\\text{src}}, \\max E)$", "max(Q̂_src, max E)")
        .replace("$\\lceil 0.9(5+1) \\rceil = 6 > 5$", "⌈0.9 × (5+1)⌉ = 6 > 5")
        .replace("$y = a + b \\cdot q_{50}$", "y = a + b · q50")
        .replace("$K$", "K")
    )
    # Tokenize **bold**, *italic*, `code`
    pattern = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")
    pos = 0
    for m in pattern.finditer(clean):
        if m.start() > pos:
            r = para.add_run(clean[pos:m.start()])
            r.font.size = Pt(base_size)
            r.font.color.rgb = base_color
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            # Handle nested backticks inside bold
            for sub in re.split(r"(`[^`]+`)", inner):
                if not sub:
                    continue
                if sub.startswith("`") and sub.endswith("`"):
                    r = para.add_run(sub[1:-1])
                    r.font.name = "Consolas"
                    r.font.size = Pt(base_size - 0.8)
                    r.bold = True
                    r.font.color.rgb = base_color
                else:
                    r = para.add_run(sub)
                    r.font.size = Pt(base_size)
                    r.bold = True
                    r.font.color.rgb = base_color
        elif tok.startswith("`") and tok.endswith("`"):
            r = para.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(base_size - 0.8)
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        elif tok.startswith("*") and tok.endswith("*"):
            r = para.add_run(tok[1:-1])
            r.font.size = Pt(base_size)
            r.italic = True
            r.font.color.rgb = base_color
        pos = m.end()
    if pos < len(clean):
        r = para.add_run(clean[pos:])
        r.font.size = Pt(base_size)
        r.font.color.rgb = base_color


def _add_table(doc: Document, lines: list[str]) -> None:
    rows_raw = []
    for ln in lines:
        s = ln.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(re.fullmatch(r":?-+:?", c) for c in cells):
            continue
        rows_raw.append(cells)
    if not rows_raw:
        return
    n_cols = max(len(r) for r in rows_raw)
    tbl = doc.add_table(rows=len(rows_raw), cols=n_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.style = "Table Grid"

    for ri, rdata in enumerate(rows_raw):
        for ci in range(n_cols):
            val = rdata[ci] if ci < len(rdata) else ""
            cell = tbl.cell(ri, ci)
            _set_cell_margins(cell, top=42, bottom=42, left=60, right=60)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if ri == 0:
                _set_cell_shading(cell, "1E3A8A")
                _add_inline_runs(p, val, base_size=8.0, base_color=RGBColor(0xFF, 0xFF, 0xFF))
                for run in p.runs:
                    run.bold = True
            else:
                if ri % 2 == 0:
                    _set_cell_shading(cell, "F8FAFC")
                _add_inline_runs(p, val, base_size=7.8, base_color=DARK)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def build_docx() -> None:
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.65)
        sec.bottom_margin = Inches(0.65)
        sec.left_margin = Inches(0.65)
        sec.right_margin = Inches(0.65)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10)
    style.font.color.rgb = DARK

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if not s or s == "---":
            i += 1
            continue

        # Table block
        if s.startswith("|"):
            tlines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tlines.append(lines[i])
                i += 1
            _add_table(doc, tlines)
            continue

        # Image block ![caption](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            cap, rel_path = m_img.group(1), m_img.group(2)
            img_path = (MD_PATH.parent / rel_path).resolve()
            if img_path.exists():
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.space_after = Pt(2)
                width_in = 6.9 if "block_diagram" in img_path.name else 6.1
                if "fig2_" in img_path.name:
                    width_in = 5.4
                p.add_run().add_picture(str(img_path), width=Inches(width_in))
                cp = doc.add_paragraph()
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.space_after = Pt(8)
                cr = cp.add_run(f"Figure: {cap}")
                cr.italic = True
                cr.font.size = Pt(8.8)
                cr.font.color.rgb = MUTED
            else:
                print(f"WARNING: image not found: {img_path}")
            i += 1
            continue

        # Headings
        if s.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(8)
            r = p.add_run(s[2:].strip())
            r.bold = True
            r.font.size = Pt(17)
            r.font.color.rgb = NAVY
            i += 1
            continue
        if s.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(11)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(s[3:].strip())
            r.bold = True
            r.font.size = Pt(12.5)
            r.font.color.rgb = NAVY
            pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="2" w:color="CBD5E1"/></w:pBdr>')
            p._p.get_or_add_pPr().append(pBdr)
            i += 1
            continue
        if s.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            r = p.add_run(s[4:].strip())
            r.bold = True
            r.font.size = Pt(10.8)
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            i += 1
            continue

        # Blockquote callout
        if s.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.2)
            p.paragraph_format.right_indent = Inches(0.2)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="EFF6FF"/>')
            p._p.get_or_add_pPr().append(shd)
            _add_inline_runs(p, s[2:], base_size=9.2, base_color=RGBColor(0x1E, 0x3A, 0x8A))
            i += 1
            continue

        # Bulleted / numbered list items
        if re.match(r"^[-*]\s+", s):
            indent = 0.25 if not ln.startswith("  ") else 0.50
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Inches(indent)
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(2)
            _add_inline_runs(p, re.sub(r"^[-*]\s+", "", s), base_size=9.5)
            i += 1
            continue
        m_num = re.match(r"^(\d+\.)\s+(.*)$", s)
        if m_num:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.22)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(3)
            rn = p.add_run(m_num.group(1) + " ")
            rn.bold = True
            rn.font.size = Pt(9.5)
            rn.font.color.rgb = NAVY
            _add_inline_runs(p, m_num.group(2), base_size=9.5)
            i += 1
            continue

        # Normal paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.15
        _add_inline_runs(p, s, base_size=9.8)
        i += 1

    # Footer with page number
    ftr = doc.sections[0].footer
    fp = ftr.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = fp.add_run("BD-04 Final Report  |  22AIE312 Big Data (Unit 3)  |  Pujari Harshith & Kaluvoyi Charan Teja")
    fr.font.size = Pt(8)
    fr.font.color.rgb = MUTED

    doc.save(OUT_DOCX)
    print(f"Saved {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_docx()
