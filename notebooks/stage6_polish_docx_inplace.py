"""Surgically polish report/Bao_cao_Khoa_hoc_du_lieu_ung_dung.docx in-place:
1. Convert mathematical formulas into native Word OMML (<m:oMath> / <m:oMathPara>).
2. Remove stray Markdown backticks (e.g. `[1]` -> [1]) while preserving all user formatting.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
import shutil

from docx import Document
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
DOCX_PATH = ROOT / "report" / "Bao_cao_Khoa_hoc_du_lieu_ung_dung.docx"
BACKUP_PATH = ROOT / ".cache" / "stage6" / "Bao_cao_Khoa_hoc_du_lieu_ung_dung_backup.docx"

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _m(tag: str, *children, **attrib) -> etree._Element:
    el = etree.Element(f"{{{M_NS}}}{tag}", **{f"{{{M_NS}}}{k}": v for k, v in attrib.items()})
    for ch in children:
        el.append(ch)
    return el


def _w(tag: str, *children, **attrib) -> etree._Element:
    el = etree.Element(f"{{{W_NS}}}{tag}", **{f"{{{W_NS}}}{k}": v for k, v in attrib.items()})
    for ch in children:
        el.append(ch)
    return el


def m_r(text: str, *, roman: bool = False, script: str | None = None) -> etree._Element:
    r_pr_children = []
    if script:
        r_pr_children.append(_m("scr", val=script))
    if roman:
        r_pr_children.append(_m("nor"))
    w_rpr = _w("rPr", _w("rFonts", ascii="Cambria Math", hAnsi="Cambria Math"))
    t = _m("t")
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    if r_pr_children:
        return _m("r", _m("rPr", *r_pr_children), w_rpr, t)
    return _m("r", w_rpr, t)


def m_frac(num: list[etree._Element], den: list[etree._Element]) -> etree._Element:
    return _m("f", _m("num", *num), _m("den", *den))


def m_sub(base: list[etree._Element], sub: list[etree._Element]) -> etree._Element:
    return _m("sSub", _m("e", *base), _m("sub", *sub))


def m_sup(base: list[etree._Element], sup: list[etree._Element]) -> etree._Element:
    return _m("sSup", _m("e", *base), _m("sup", *sup))


def m_acc(base: list[etree._Element], chr_val: str) -> etree._Element:
    return _m("acc", _m("accPr", _m("chr", val=chr_val)), _m("e", *base))


def m_nary(chr_val: str, sub: list[etree._Element], sup: list[etree._Element], expr: list[etree._Element]) -> etree._Element:
    nary_pr = _m("naryPr", _m("chr", val=chr_val), _m("limLoc", val="undOvr"))
    return _m("nary", nary_pr, _m("sub", *sub), _m("sup", *sup), _m("e", *expr))


def m_lim_low(base: list[etree._Element], lim: list[etree._Element]) -> etree._Element:
    return _m("limLow", _m("e", *base), _m("lim", *lim))


def m_delim(inner: list[etree._Element], beg: str = "(", end: str = ")") -> etree._Element:
    return _m("d", _m("dPr", _m("begChr", val=beg), _m("endChr", val=end)), _m("e", *inner))


def m_omath(children: list[etree._Element]) -> etree._Element:
    return _m("oMath", *children)


def m_omath_para(children: list[etree._Element]) -> etree._Element:
    return _m("oMathPara", _m("oMath", *children))


# --- Formula Builders ---
def eq_gamma_2() -> etree._Element:
    return m_omath([m_r("γ = 2.0")])


def eq_wc() -> etree._Element:
    return m_omath([
        m_sub([m_r("w")], [m_r("c")]),
        m_r(" = "),
        m_frac([m_r("N")], [m_r("3 × "), m_sub([m_r("N")], [m_r("c")])]),
    ])


def eq_mnb() -> etree._Element:
    return m_omath([
        m_acc([m_r("y")], "\u0302"),
        m_r(" = "),
        m_lim_low([m_r("argmax", roman=True)], [m_r("c")]),
        m_r(" P"),
        m_delim([m_r("c")]),
        m_nary(
            "∏",
            [m_r("i = 1")],
            [m_r("V")],
            [m_sup([m_r("P"), m_delim([m_sub([m_r("w")], [m_r("i")]), m_r(" | c")])], [m_sub([m_r("x")], [m_r("i")])])],
        ),
    ])


def eq_pwic() -> etree._Element:
    return m_omath([m_r("P"), m_delim([m_sub([m_r("w")], [m_r("i")]), m_r(" | c")])])


def eq_alpha() -> etree._Element:
    return m_omath([m_r("α")])


def eq_logreg() -> etree._Element:
    num = [
        m_r("exp", roman=True),
        m_delim([m_sup([m_sub([m_r("w")], [m_r("c")])], [m_r("⊤", roman=True)]), m_r("x + "), m_sub([m_r("b")], [m_r("c")])]),
    ]
    den = [
        m_nary(
            "∑",
            [m_r("k = 1")],
            [m_r("3")],
            [
                m_r("exp", roman=True),
                m_delim([m_sup([m_sub([m_r("w")], [m_r("k")])], [m_r("⊤", roman=True)]), m_r("x + "), m_sub([m_r("b")], [m_r("k")])]),
            ],
        )
    ]
    return m_omath([m_r("P"), m_delim([m_r("y = c | x")]), m_r(" = "), m_frac(num, den)])


def eq_h768() -> etree._Element:
    return m_omath([m_r("H = 768")])


def eq_focal_display() -> etree._Element:
    return m_omath_para([
        m_sub([m_r("L", script="script")], [m_r("FL", roman=True)]),
        m_r(" = −"),
        m_sub([m_r("α")], [m_r("y")]),
        m_sup([m_delim([m_r("1 − "), m_sub([m_r("p")], [m_r("y")])])], [m_r("γ")]),
        m_r(" log", roman=True),
        m_delim([m_sub([m_r("p")], [m_r("y")])]),
    ])


def eq_soft_voting() -> etree._Element:
    return m_omath([
        m_acc([m_r("p")], "\u0304"),
        m_delim([m_r("y | x")]),
        m_r(" = "),
        m_frac([m_r("1")], [m_r("M")]),
        m_nary("∑", [m_r("m = 1")], [m_r("M")], [m_sub([m_r("p")], [m_r("m")]), m_delim([m_r("y | x")])]),
    ])


def eq_argmax_p() -> etree._Element:
    return m_omath([m_lim_low([m_r("argmax", roman=True)], [m_r("c")]), m_r(" p"), m_delim([m_r("c | x")])])


def eq_w_tuple() -> etree._Element:
    return m_omath([
        m_delim([
            m_sub([m_r("w")], [m_r("neg", roman=True)]),
            m_r(", 1.0, "),
            m_sub([m_r("w")], [m_r("pos", roman=True)]),
        ])
    ])


def eq_argmax_wp() -> etree._Element:
    return m_omath([
        m_acc([m_r("y")], "\u0302"),
        m_r(" = "),
        m_lim_low([m_r("argmax", roman=True)], [m_r("c")]),
        m_delim([m_sub([m_r("w")], [m_r("c")]), m_r(" · p"), m_delim([m_r("c | x")])]),
    ])


def clean_backticks_in_paragraph(p) -> int:
    """Remove paired backticks in runs (and across runs if split), leaving single apostrophe backticks untouched."""
    changed = 0
    for run in p.runs:
        if "`" in run.text:
            new_text = re.sub(r"`([^`]+)`", r"\1", run.text)
            if new_text != run.text:
                run.text = new_text
                changed += 1

    # Handle any paired backticks split across adjacent runs (e.g. '`' + 'foo' + '`')
    full = p.text
    if full.count("`") >= 2:
        # Remove backticks only if there is an even number or paired matches in full text
        pairs = list(re.finditer(r"`([^`]+)`", full))
        if pairs:
            to_remove = set()
            for m in pairs:
                to_remove.add(m.start())
                to_remove.add(m.end() - 1)
            offset = 0
            for run in p.runs:
                t = run.text
                out = []
                for idx, ch in enumerate(t):
                    if (offset + idx) not in to_remove:
                        out.append(ch)
                    else:
                        changed += 1
                run.text = "".join(out)
                offset += len(t)
    return changed


def replace_spans_with_omml(p, replacements: list[tuple[str, callable]]) -> int:
    """Replace exact text spans in paragraph p with OMML elements while preserving surrounding run rPr."""
    full_text = p.text
    matches: list[tuple[int, int, callable]] = []
    for target, builder in replacements:
        start = 0
        while True:
            idx = full_text.find(target, start)
            if idx == -1:
                break
            # Avoid overlapping matches
            end = idx + len(target)
            if not any(not (end <= s or idx >= e) for s, e, _ in matches):
                matches.append((idx, end, builder))
            start = end
    if not matches:
        return 0
    matches.sort(key=lambda x: x[0])

    # Snapshot character-level rPr from existing runs
    char_rpr: list[etree._Element | None] = []
    for run in p.runs:
        rpr = run._r.find(f"{{{W_NS}}}rPr")
        for _ in run.text:
            char_rpr.append(deepcopy(rpr) if rpr is not None else None)

    # Remove all existing run elements (keep pPr intact!)
    p_el = p._p
    for child in list(p_el):
        if child.tag != f"{{{W_NS}}}pPr":
            p_el.remove(child)

    def append_text_segment(seg_start: int, seg_end: int) -> None:
        if seg_start >= seg_end:
            return
        cur_rpr = char_rpr[seg_start]
        cur_xml = etree.tostring(cur_rpr) if cur_rpr is not None else b""
        buf = [full_text[seg_start]]
        for pos in range(seg_start + 1, seg_end):
            rpr = char_rpr[pos]
            rxml = etree.tostring(rpr) if rpr is not None else b""
            if rxml == cur_xml:
                buf.append(full_text[pos])
            else:
                _emit_run(p_el, "".join(buf), cur_rpr)
                cur_rpr = rpr
                cur_xml = rxml
                buf = [full_text[pos]]
        _emit_run(p_el, "".join(buf), cur_rpr)

    cursor = 0
    for s, e, builder in matches:
        append_text_segment(cursor, s)
        p_el.append(builder())
        cursor = e
    append_text_segment(cursor, len(full_text))
    return len(matches)


def _emit_run(p_el: etree._Element, text: str, rpr: etree._Element | None) -> None:
    r = etree.Element(f"{{{W_NS}}}r")
    if rpr is not None:
        r.append(deepcopy(rpr))
    t = etree.Element(f"{{{W_NS}}}t")
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    r.append(t)
    p_el.append(r)


def main() -> None:
    BACKUP_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DOCX_PATH, BACKUP_PATH)

    doc = Document(DOCX_PATH)
    bt_cleaned = 0
    for p in doc.paragraphs:
        bt_cleaned += clean_backticks_in_paragraph(p)
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    bt_cleaned += clean_backticks_in_paragraph(p)

    # Inline and display math replacements
    omml_count = 0
    for p in doc.paragraphs:
        txt = p.text
        reps: list[tuple[str, callable]] = []
        if txt.strip() == "L_FL = -α_y (1 - p_y)^γ log(p_y)":
            reps.append((txt.strip(), eq_focal_display))
        else:
            if "w_c = (N) / (3 × N_c)" in txt:
                reps.append(("w_c = (N) / (3 × N_c)", eq_wc))
            if "γ = 2.0" in txt:
                reps.append(("γ = 2.0", eq_gamma_2))
            if "ŷ = argmax_c P(c) ∏_i=1^V P(w_i | c)^x_i" in txt:
                reps.append(("ŷ = argmax_c P(c) ∏_i=1^V P(w_i | c)^x_i", eq_mnb))
            if "P(w_i | c)" in txt:
                reps.append(("P(w_i | c)", eq_pwic))
            if "hệ số làm mịn Laplace/Lidstone α" in txt or "khi α lớn" in txt:
                reps.append((" α", lambda: [m_r(" "), eq_alpha()][1]))
            if "P(y = c | x) = (exp(w_c^ᵀ x + b_c)) / (∑_k=1)^3 exp(w_k^ᵀ x + b_k)" in txt:
                reps.append(("P(y = c | x) = (exp(w_c^ᵀ x + b_c)) / (∑_k=1)^3 exp(w_k^ᵀ x + b_k)", eq_logreg))
            if "H=768" in txt:
                reps.append(("H=768", eq_h768))
            if "p̄(y | x) = (1) / (M) ∑_m=1^M p_m(y | x)" in txt:
                reps.append(("p̄(y | x) = (1) / (M) ∑_m=1^M p_m(y | x)", eq_soft_voting))
            if "argmax_c p(c | x)" in txt:
                reps.append(("argmax_c p(c | x)", eq_argmax_p))
            if "(w_neg, 1.0, w_pos)" in txt:
                reps.append(("(w_neg, 1.0, w_pos)", eq_w_tuple))
            if "ŷ = argmax_c (w_c · p(c | x))" in txt:
                reps.append(("ŷ = argmax_c (w_c · p(c | x))", eq_argmax_wp))

        if reps:
            # Special handling for " α" so the leading space stays regular text
            if any(k == " α" for k, _ in reps):
                new_reps = []
                for k, fn in reps:
                    if k == " α":
                        # Replace exact "α" only when preceded by space
                        idx = txt.find(" α")
                        if idx != -1:
                            new_reps.append(("α", eq_alpha))
                    else:
                        new_reps.append((k, fn))
                reps = new_reps
            omml_count += replace_spans_with_omml(p, reps)

    doc.save(DOCX_PATH)
    print(f"Polished {DOCX_PATH}: backtick fixes={bt_cleaned}, OMML equations inserted={omml_count}")


if __name__ == "__main__":
    main()
