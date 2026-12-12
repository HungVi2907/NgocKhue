"""Convert report/bao_cao_day_du.md into a DOCX matching docs/Báo cáo Khoa học dữ liệu ứng dụng.docx."""

from __future__ import annotations

from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "docs" / "Báo cáo Khoa học dữ liệu ứng dụng.docx"
MD_PATH = ROOT / "report" / "bao_cao_day_du.md"
DOCX_PATH = ROOT / "report" / "Bao_cao_Khoa_hoc_du_lieu_ung_dung.docx"

BLACK = RGBColor(0x00, 0x00, 0x00)
COVER_TITLE = (
    "PHÂN TÍCH CẢM XÚC TRÊN TWITTER:\n"
    "NGHIÊN CỨU SO SÁNH CÁC MÔ HÌNH HỌC MÁY TRUYỀN THỐNG VÀ MÔ HÌNH TRANSFORMER"
)


def latex_to_unicode(expr: str) -> str:
    s = expr.strip()
    replacements = [
        (r"\\mathcal\{L\}_\{\\text\{FL\}\}", "L_FL"),
        (r"\\bar\{p\}", "p̄"),
        (r"\\hat\{y\}", "ŷ"),
        (r"\\arg\\max_c", "argmax_c"),
        (r"\\arg\\max", "argmax"),
        (r"\\sum_\{([^}]*)\}", r"∑_{\1}"),
        (r"\\prod_\{([^}]*)\}", r"∏_{\1}"),
        (r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1) / (\2)"),
        (r"\\text\{([^}]*)\}", r"\1"),
        (r"\\exp\(", "exp("),
        (r"\\log\(", "log("),
        (r"\\big\(", "("),
        (r"\\big\)", ")"),
        (r"\\top", "ᵀ"),
        (r"\\mid", "|"),
        (r"\\times", "×"),
        (r"\\cdot", "·"),
        (r"\\gamma", "γ"),
        (r"\\alpha", "α"),
        (r"\\leftrightarrow", "↔"),
        (r"\\rightarrow", "→"),
        (r"\\ge", "≥"),
        (r"\\le", "≤"),
        (r"\\pm", "±"),
        (r"\{", ""),
        (r"\}", ""),
    ]
    for pat, rep in replacements:
        s = re.sub(pat, rep, s)
    return re.sub(r"\s+", " ", s).strip()


def replace_inline_math(text: str) -> str:
    return re.sub(r"\$([^$]+)\$", lambda m: latex_to_unicode(m.group(1)), text)


def add_formatted_runs(
    paragraph,
    text: str,
    *,
    font_size: float | None = None,
    base_bold: bool = False,
    base_italic: bool = False,
) -> None:
    text = replace_inline_math(text)
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            run = paragraph.add_run(text[pos : m.start()])
            run.font.name = "Times New Roman"
            if font_size is not None:
                run.font.size = Pt(font_size)
            run.font.color.rgb = BLACK
            run.bold = base_bold
            run.italic = base_italic
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            run = paragraph.add_run(tok[2:-2])
            run.bold = True
            run.italic = base_italic
        elif tok.startswith("*") and tok.endswith("*"):
            run = paragraph.add_run(tok[1:-1])
            run.bold = base_bold
            run.italic = True
        else:
            run = paragraph.add_run(tok[1:-1])
            run.bold = base_bold
            run.italic = base_italic
        run.font.name = "Times New Roman"
        if font_size is not None:
            run.font.size = Pt(font_size)
        run.font.color.rgb = BLACK
        pos = m.end()
    if pos < len(text):
        run = paragraph.add_run(text[pos:])
        run.font.name = "Times New Roman"
        if font_size is not None:
            run.font.size = Pt(font_size)
        run.font.color.rgb = BLACK
        run.bold = base_bold
        run.italic = base_italic


def insert_para_before(doc: Document, anchor_el, text: str = "", *, style: str = "Report Body", font_size: float | None = None, bold: bool = False, italic: bool = False):
    p = doc.add_paragraph(style=style)
    if text:
        add_formatted_runs(p, text, font_size=font_size, base_bold=bold, base_italic=italic)
    anchor_el.addprevious(p._p)
    return p


def insert_page_break_before(doc: Document, anchor_el) -> None:
    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)
    anchor_el.addprevious(p._p)


def set_template_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    existing = tblPr.find(qn("w:tblBorders"))
    if existing is not None:
        tblPr.remove(existing)
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="4" w:space="0" w:color="6D6D6D"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="6D6D6D"/>'
        '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="6D6D6D"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="6D6D6D"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="6D6D6D"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="6D6D6D"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_row_cant_split(row, is_header: bool = False) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    if is_header:
        trPr.append(OxmlElement("w:tblHeader"))


def insert_table_before(doc: Document, anchor_el, lines: list[str]) -> None:
    rows_raw = [line.strip().strip("|").split("|") for line in lines]
    headers = [c.strip() for c in rows_raw[0]]
    align_tokens = [c.strip() for c in rows_raw[1]]
    alignments = [
        WD_ALIGN_PARAGRAPH.RIGHT if tok.endswith(":") and not tok.startswith(":")
        else WD_ALIGN_PARAGRAPH.CENTER if tok.startswith(":") and tok.endswith(":")
        else WD_ALIGN_PARAGRAPH.LEFT
        for tok in align_tokens
    ]
    data_rows = [[c.strip() for c in r] for r in rows_raw[2:]]

    table = doc.add_table(rows=1 + len(data_rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_template_table_borders(table)

    hdr_row = table.rows[0]
    set_row_cant_split(hdr_row, is_header=True)
    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, "EDEDED")
        p = cell.paragraphs[0]
        p.style = doc.styles["Report Table"]
        p.alignment = alignments[j] if j < len(alignments) else WD_ALIGN_PARAGRAPH.LEFT
        add_formatted_runs(p, htext.replace("**", ""), font_size=12.0, base_bold=True)

    for rdata in data_rows:
        row = table.add_row()
        set_row_cant_split(row, is_header=False)
        for j in range(len(headers)):
            cell = row.cells[j]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.style = doc.styles["Report Table"]
            p.alignment = alignments[j] if j < len(alignments) else WD_ALIGN_PARAGRAPH.LEFT
            val = rdata[j] if j < len(rdata) else ""
            add_formatted_runs(p, val, font_size=12.0)

    anchor_el.addprevious(table._tbl)


def insert_image_before(doc: Document, anchor_el, img_rel: str, caption_line: str | None) -> None:
    img_path = (MD_PATH.parent / img_rel).resolve()
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing image: {img_path}")

    with Image.open(img_path) as im:
        w_px, h_px = im.size
    max_w_in, max_h_in = 5.9, 4.1
    width_in = max_w_in
    if width_in * (h_px / max(w_px, 1)) > max_h_in:
        width_in = max_h_in * (w_px / max(h_px, 1))

    p_img = doc.add_paragraph(style="Report Figure")
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    anchor_el.addprevious(p_img._p)

    if caption_line:
        cap_text = caption_line.strip()
        if cap_text.startswith("*") and cap_text.endswith("*"):
            cap_text = cap_text[1:-1]
        insert_para_before(doc, anchor_el, cap_text, style="Report Caption", font_size=13.0, bold=True)


def parse_markdown_sections(lines: list[str]) -> dict:
    """Split bao_cao_day_du.md into front_matter, body_blocks, references, appendix, and metadata lists."""
    toc_entries = []
    figures = []
    tables_meta = [
        "Bảng 2.1 Phân bố nhãn và độ dài tweet trên ba tập TweetEval Sentiment",
        "Bảng 4.1 Kết quả các mô hình cơ sở trên tập validation",
        "Bảng 4.2 So sánh kết quả cuối cùng trên tập kiểm tra chính thức (12.284 tweet)",
        "Bảng 4.3 Độ trễ suy luận trên CPU và dung lượng các mô hình",
    ]

    # Collect TOC & figure captions
    for i, line in enumerate(lines):
        st = line.strip()
        if st.startswith("## CHƯƠNG ") or st.startswith("## KẾT LUẬN") or st.startswith("## TÀI LIỆU THAM KHẢO") or st.startswith("## PHỤ LỤC"):
            toc_entries.append((1, st[3:].strip()))
        elif st.startswith("### ") and not st.startswith("### Trang bìa") and not st.startswith("### Mục lục") and not st.startswith("### Danh mục") and not st.startswith("### Tóm tắt") and not st.startswith("### Hướng dẫn"):
            toc_entries.append((2, st[4:].strip()))
        elif st.startswith("*Hình "):
            figures.append(st.strip("*"))

    # Find key section line indices
    idx_abs = next(i for i, l in enumerate(lines) if l.strip() == "### Tóm tắt đồ án")
    idx_ch1 = next(i for i, l in enumerate(lines) if l.strip().startswith("## CHƯƠNG 1"))
    idx_ref = next(i for i, l in enumerate(lines) if l.strip() == "## TÀI LIỆU THAM KHẢO")
    idx_app = next(i for i, l in enumerate(lines) if l.strip() == "## PHỤ LỤC")

    # Extract abbreviation table from front matter
    idx_abbr_tbl = next(i for i, l in enumerate(lines) if l.strip().startswith("| Từ viết tắt"))
    abbr_lines = []
    j = idx_abbr_tbl
    while j < idx_abs and lines[j].strip().startswith("|"):
        abbr_lines.append(lines[j])
        j += 1

    abstract_lines = [l.strip() for l in lines[idx_abs + 1 : idx_ch1] if l.strip() and l.strip() != "---"]
    body_lines = lines[idx_ch1:idx_ref]
    ref_lines = [l.strip() for l in lines[idx_ref + 1 : idx_app] if l.strip() and l.strip() != "---"]
    app_lines = lines[idx_app + 1 :]

    return {
        "toc": toc_entries,
        "figures": figures,
        "tables_meta": tables_meta,
        "abbr_lines": abbr_lines,
        "abstract_lines": abstract_lines,
        "body_lines": body_lines,
        "ref_lines": ref_lines,
        "app_lines": app_lines,
    }


def build_docx() -> None:
    doc = Document(TEMPLATE_PATH)

    # Update cover title on Section 0 while keeping all cover metadata intact
    for p in doc.paragraphs[:30]:
        if "PHÂN TÍCH CẢM XÚC TWEET" in p.text or "VỚI TWEETEVAL SENTIMENT" in p.text:
            p.clear()
            r = p.add_run(COVER_TITLE)
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(17)
            r.font.color.rgb = BLACK
            break

    # Locate the 3 section-break paragraphs in document body
    break_paras = [
        p for p in doc.paragraphs
        if p._p.pPr is not None and p._p.pPr.find(qn("w:sectPr")) is not None
    ]
    if len(break_paras) != 3:
        raise RuntimeError(f"Expected 3 section break paragraphs in template, found {len(break_paras)}")
    b0, b1, b2 = break_paras[0]._p, break_paras[1]._p, break_paras[2]._p

    body_el = doc._body._body
    final_sect = body_el.find(qn("w:sectPr"))

    def clear_between(start_el, end_el):
        children = list(body_el)
        started = False
        for child in children:
            if child is start_el:
                started = True
                continue
            if child is end_el:
                break
            if started:
                body_el.remove(child)

    clear_between(b0, b1)
    clear_between(b1, b2)
    clear_between(b2, final_sect)

    md_lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    parsed = parse_markdown_sections(md_lines)

    # --- Zone 1: Front matter (before b1, lowerRoman) ---
    insert_para_before(doc, b1, "TÓM TẮT", style="Report Front", font_size=14.0, bold=True)
    for aline in parsed["abstract_lines"]:
        insert_para_before(doc, b1, aline, style="Report Body", font_size=13.0)

    insert_page_break_before(doc, b1)
    insert_para_before(doc, b1, "MỤC LỤC", style="Report Front", font_size=14.0, bold=True)
    for lvl, title in parsed["toc"]:
        p = insert_para_before(doc, b1, title, style="Report Index", font_size=13.0, bold=(lvl == 1))
        if lvl == 2:
            p.paragraph_format.left_indent = Cm(0.6)

    insert_page_break_before(doc, b1)
    insert_para_before(doc, b1, "DANH MỤC TỪ VIẾT TẮT", style="Report Front", font_size=14.0, bold=True)
    insert_table_before(doc, b1, parsed["abbr_lines"])

    insert_para_before(doc, b1, "DANH MỤC BẢNG BIỂU", style="Report Front", font_size=14.0, bold=True)
    for tcap in parsed["tables_meta"]:
        insert_para_before(doc, b1, tcap, style="Report Index", font_size=13.0)

    insert_para_before(doc, b1, "DANH MỤC HÌNH ẢNH", style="Report Front", font_size=14.0, bold=True)
    for fcap in parsed["figures"]:
        insert_para_before(doc, b1, fcap, style="Report Index", font_size=13.0)

    # --- Zone 2: Main chapters + References (before b2, decimal page 1+) ---
    blines = parsed["body_lines"]
    i = 0
    n = len(blines)
    first_chapter = True
    table_idx = 0
    chapter_table_captions = parsed["tables_meta"]

    while i < n:
        line = blines[i]
        stripped = line.strip()
        if not stripped or stripped == "---":
            i += 1
            continue

        # Display math $$...$$
        if stripped.startswith("$$"):
            if stripped.endswith("$$") and len(stripped) > 4:
                math_expr = stripped[2:-2]
                i += 1
            else:
                parts = [stripped[2:]]
                i += 1
                while i < n and not blines[i].strip().endswith("$$"):
                    parts.append(blines[i].strip())
                    i += 1
                if i < n:
                    parts.append(blines[i].strip()[:-2])
                    i += 1
                math_expr = " ".join(parts)
            p = insert_para_before(doc, b2, latex_to_unicode(math_expr), style="Report Figure", font_size=12.5, italic=True)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            continue

        if stripped.startswith("## "):
            if not first_chapter:
                insert_page_break_before(doc, b2)
            first_chapter = False
            insert_para_before(doc, b2, stripped[3:].strip(), style="Heading 1", font_size=14.0, bold=True)
            i += 1
            continue
        if stripped.startswith("### "):
            insert_para_before(doc, b2, stripped[4:].strip(), style="Heading 2", font_size=13.0, bold=True)
            i += 1
            continue
        if stripped.startswith("#### "):
            insert_para_before(doc, b2, stripped[5:].strip(), style="Heading 2", font_size=13.0, bold=True, italic=True)
            i += 1
            continue

        img_match = re.match(r"^!\[[^\]]*\]\(([^)]+)\)$", stripped)
        if img_match:
            cap = None
            if i + 1 < n and blines[i + 1].strip().startswith("*Hình "):
                cap = blines[i + 1].strip()
                i += 2
            else:
                i += 1
            insert_image_before(doc, b2, img_match.group(1), cap)
            continue

        if stripped.startswith("|") and i + 1 < n and blines[i + 1].strip().startswith("|") and "---" in blines[i + 1]:
            if table_idx < len(chapter_table_captions):
                cap_p = insert_para_before(doc, b2, chapter_table_captions[table_idx], style="Report Caption", font_size=13.0, bold=True)
                cap_p.paragraph_format.keep_with_next = True
                table_idx += 1
            tlines = []
            while i < n and blines[i].strip().startswith("|"):
                tlines.append(blines[i])
                i += 1
            insert_table_before(doc, b2, tlines)
            continue

        if line.startswith("   - ") or line.startswith("  - "):
            p = insert_para_before(doc, b2, "• " + stripped[2:].strip(), style="Report Body", font_size=13.0)
            p.paragraph_format.left_indent = Cm(1.5)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            i += 1
            continue

        if stripped.startswith("- "):
            p = insert_para_before(doc, b2, "• " + stripped[2:].strip(), style="Report Body", font_size=13.0)
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            i += 1
            continue

        num_match = re.match(r"^(\d+\.)\s+(.*)$", stripped)
        if num_match:
            p = insert_para_before(doc, b2, f"{num_match.group(1)} {num_match.group(2).strip()}", style="Report Body", font_size=13.0)
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            i += 1
            continue

        insert_para_before(doc, b2, stripped, style="Report Body", font_size=13.0)
        i += 1

    # References at end of Section 2
    insert_page_break_before(doc, b2)
    insert_para_before(doc, b2, "TÀI LIỆU THAM KHẢO", style="Report Front", font_size=14.0, bold=True)
    for rline in parsed["ref_lines"]:
        text = rline[2:].strip() if rline.startswith("- ") else rline
        insert_para_before(doc, b2, text, style="Report Reference", font_size=13.0)

    # --- Zone 3: Appendix (before final_sect) ---
    insert_para_before(doc, final_sect, "PHỤ LỤC", style="Report Front", font_size=14.0, bold=True)
    for aline in parsed["app_lines"]:
        st = aline.strip()
        if not st or st == "---":
            continue
        if st.startswith("### "):
            insert_para_before(doc, final_sect, st[4:].strip(), style="Heading 2", font_size=13.0, bold=True)
        else:
            num_match = re.match(r"^(\d+\.)\s+(.*)$", st)
            txt = f"{num_match.group(1)} {num_match.group(2).strip()}" if num_match else st
            insert_para_before(doc, final_sect, txt, style="Report Appendix", font_size=13.0)

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(DOCX_PATH)
    print(f"Saved template-formatted DOCX to {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_docx()
