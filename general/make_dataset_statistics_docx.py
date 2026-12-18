"""
Build Word tables from general/tables/dataset_statistics.json, styled to match
Predicting_Science_at_Risk_Murawka.docx (Arial, 9.5 pt cells, bold 10 pt caption above,
grey #808080 borders, #E7ECF2 header shading, 6.5 in table width).

Run from the repo root after dataset_statistics.py:
    python general/make_dataset_statistics_docx.py
Requires: python-docx
"""
import json
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, Twips

ROOT = Path(__file__).resolve().parent
D = json.loads((ROOT / "tables" / "dataset_statistics.json").read_text())
OUT = ROOT / "tables" / "dataset_statistics.docx"

FONT, CELL_PT, CAP_PT, NOTE_PT = "Arial", 9.5, 10, 8.5
HEAD_FILL, PANEL_FILL, BORDER = "E7ECF2", "F4F6F9", "808080"
n = lambda v: f"{int(v):,}"
p1 = lambda v: f"{v:.1f}"


# ----------------------------------------------------------------------------- low-level helpers
def set_cell_fill(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), BORDER)
        borders.append(el)
    tblPr.append(borders)


def set_cell_margins(table, left=85, right=85, top=15, bottom=15):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side, v in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), str(v))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


def fix_widths(table, widths):
    """Fixed layout with explicit grid + per-cell widths (Word and Google Docs both honour this)."""
    table.autofit = False
    tblPr = table._tbl.tblPr
    layout = tblPr.find(qn("w:tblLayout"))  # autofit=False already creates it
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblPr.append(layout)
    layout.set(qn("w:type"), "fixed")
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(sum(widths)))
    tblW.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(w))
    for row in table.rows:
        for cell, w in zip(row.cells, widths):
            cell.width = Twips(w)


def mark_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))  # schema order: cantSplit before tblHeader
    h = OxmlElement("w:tblHeader")
    h.set(qn("w:val"), "true")
    trPr.append(h)


def write(cell, text, bold=False, italic=False, align="left", indent=False, size=CELL_PT):
    cell.text = ""
    par = cell.paragraphs[0]
    par.paragraph_format.space_after = Pt(0)
    par.paragraph_format.space_before = Pt(0)
    par.paragraph_format.line_spacing = 1.15
    if indent:
        par.paragraph_format.left_indent = Inches(0.15)
    par.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "right": WD_ALIGN_PARAGRAPH.RIGHT,
                     "center": WD_ALIGN_PARAGRAPH.CENTER}[align]
    run = par.add_run(text)
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    run.bold, run.italic = bold, italic


def caption(doc, text):
    par = doc.add_paragraph()
    par.paragraph_format.keep_with_next = True
    par.paragraph_format.space_before = Pt(10)
    par.paragraph_format.space_after = Pt(6)
    r = par.add_run(text)
    r.font.name, r.font.size, r.bold = FONT, Pt(CAP_PT), True


def note(doc, text):
    par = doc.add_paragraph()
    par.paragraph_format.space_before = Pt(4)
    par.paragraph_format.space_after = Pt(12)
    r = par.add_run(text)
    r.font.name, r.font.size, r.italic = FONT, Pt(NOTE_PT), False


TBLPR_ORDER = ["tblStyle", "tblpPr", "tblOverlap", "bidiVisual", "tblStyleRowBandSize", "tblStyleColBandSize",
               "tblW", "jc", "tblCellSpacing", "tblInd", "tblBorders", "shd", "tblLayout", "tblCellMar",
               "tblLook", "tblCaption", "tblDescription"]


def order_tblpr(table):
    tblPr = table._tbl.tblPr
    kids = list(tblPr)
    rank = lambda el: TBLPR_ORDER.index(el.tag.split("}")[1]) if el.tag.split("}")[1] in TBLPR_ORDER else 99
    for el in kids:
        tblPr.remove(el)
    for el in sorted(kids, key=rank):
        tblPr.append(el)


def fix_settings_zoom(doc):
    z = doc.settings.element.find(qn("w:zoom"))
    if z is not None and z.get(qn("w:percent")) is None:
        z.set(qn("w:percent"), "100")


class Builder:
    def __init__(self, doc, widths):
        self.t = doc.add_table(rows=0, cols=len(widths))
        self.t.alignment = WD_TABLE_ALIGNMENT.CENTER
        self.widths = widths

    def row(self, values, bold=False, fill=None, header=False, first_indent=False, aligns=None):
        r = self.t.add_row()
        for i, (cell, v) in enumerate(zip(r.cells, values)):
            a = (aligns[i] if aligns else ("left" if i == 0 else "right"))
            write(cell, v, bold=bold or header, align=a, indent=(i == 0 and first_indent))
            if fill:
                set_cell_fill(cell, fill)
        if header:
            mark_header(r)
        return r

    def panel(self, title):
        r = self.t.add_row()
        merged = r.cells[0].merge(r.cells[-1])
        write(merged, title, bold=True, italic=True)
        set_cell_fill(merged, PANEL_FILL)
        return r

    def merged_value_row(self, label, spans):
        """label + list of (value, ncols) merged spans."""
        r = self.t.add_row()
        write(r.cells[0], label)
        c = 1
        for v, k in spans:
            cell = r.cells[c].merge(r.cells[c + k - 1]) if k > 1 else r.cells[c]
            write(cell, v, align="center")
            c += k
        return r

    def finish(self):
        set_table_borders(self.t)
        set_cell_margins(self.t)
        fix_widths(self.t, self.widths)
        order_tblpr(self.t)


# ----------------------------------------------------------------------------- Grant Witness table
def gw_table(doc):
    g = D["gw"]
    caption(doc, "Table X: Grant termination (Grant Witness) dataset: class composition, splits, "
                 "coverage and feature-group missingness of the modelling sample.")
    b = Builder(doc, [3600, 1440, 1440, 1440, 1440])
    b.row(["", "N", "Positive", "Negative", "Prevalence (%)"], header=True, fill=HEAD_FILL,
          aligns=["left", "right", "right", "right", "right"])
    panels = {"A. Class composition": "A. Class composition (after abstract de-duplication)",
              "B. Splits": "B. Train/test splits (stratified 80/20, seed 42)"}
    cur = None
    for r in g["rows"]:
        if r["panel"] != cur:
            b.panel(panels[r["panel"]])
            cur = r["panel"]
        b.row([r["label"], n(r["N"]), n(r["Pos"]), n(r["Neg"]), p1(r["Prev"])], first_indent=r["indent"])

    b.panel("C. Coverage")
    for k, v in g["coverage"]:
        b.merged_value_row(k, [(v, 4)])

    b.panel("D. Missingness by feature group (% of records)")
    b.row(["Feature group (source fields)", "All", "Positive", "Negative", ""], bold=True)
    for m in g["missing"]:
        label = m["group"] if (not m["fields"] or "(" in m["group"]) else f"{m['group']} ({m['fields']})"
        b.row([label, p1(m["All"]), p1(m["Pos"]), p1(m["Neg"]), ""])
    b.finish()
    note(doc, "Note. Positive class = grant status Terminated or Frozen Funding (CDC excluded: no abstracts). "
              "5-fold stratified cross-validation is run within the training set. Missing financial values are "
              "imputed with training-set medians and missing states coded as a separate category. Start date is "
              "missing for 98% of terminated NIH grants (39% of other NIH grants) and is therefore not used as a model feature. Keyword-risk and text-property features are derived from title and abstract "
              "and therefore have no missing values. Dataset series are not defined for grants.")


# ----------------------------------------------------------------------------- DRP table
def drp_table(doc):
    d = D["drp"]
    bp, sp = d["broad"], d["sa"]
    caption(doc, "Table Y: Data vulnerability (Data Rescue Project) datasets: class composition, splits, "
                 "per-agency counts, coverage and feature-group missingness for the broad and same-agency "
                 "negative pools.")
    W = [2520] + [855] * 8
    b = Builder(doc, W)
    # two-level header
    r = b.t.add_row()
    write(r.cells[0], "", bold=True)
    c1 = r.cells[1].merge(r.cells[4]); write(c1, "Broad pool", bold=True, align="center")
    c2 = r.cells[5].merge(r.cells[8]); write(c2, "Same-agency pool", bold=True, align="center")
    for c in (r.cells[0], c1, c2):
        set_cell_fill(c, HEAD_FILL)
    mark_header(r)
    b.row(["", "N", "Pos.", "Neg.", "Prev. (%)", "N", "Pos.", "Neg.", "Prev. (%)"], header=True, fill=HEAD_FILL)

    cells = lambda c: [n(c["N"]), n(c["Pos"]), n(c["Neg"]), p1(c["Prev"])]
    b.panel("A. Class composition and splits (stratified 80/20, seed 42)")
    b.row(["All records"] + cells(bp["all"]) + cells(sp["all"]))
    b.row(["Train (5-fold CV pool)"] + cells(bp["train"]) + cells(sp["train"]))
    b.row(["Held-out test"] + cells(bp["test"]) + cells(sp["test"]))

    b.panel("B. Per publishing agency (top 8 by number of positives)")
    for a in d["per_agency"]:
        b.row([a["publisher"]] + cells(a["broad"]) + cells(a["sa"]), first_indent=True)

    b.panel("C. Coverage")
    cov = [
        ("Publishing agencies (all / with positives)", f"{bp['n_publishers']} / {bp['n_publishers_pos']}",
         f"{sp['n_publishers']} / {sp['n_publishers_pos']}"),
        ("Parent organisations (institutions)", n(bp["n_orgs"]), n(sp["n_orgs"])),
        ("Unique dataset series", n(bp["n_series"]), n(sp["n_series"])),
        ("Dataset series: positives / negatives", f"{bp['n_series_pos']:,} / {bp['n_series_neg']:,}",
         f"{sp['n_series_pos']:,} / {sp['n_series_neg']:,}"),
        ("Dataset series in both classes", n(bp["series_shared"]), n(sp["series_shared"])),
    ]
    for k, vb, vs in cov:
        b.merged_value_row(k, [(vb, 4), (vs, 4)])

    b.panel("D. Missingness by feature group (% of records with source field empty)")
    b.row(["Feature group", "All", "Pos.", "Neg.", "", "All", "Pos.", "Neg.", ""], bold=True)
    for m in d["missing"]:
        mb, ms = m["broad"], m["sa"]
        b.row([m["group"], p1(mb["All"]), p1(mb["Pos"]), p1(mb["Neg"]), "",
               p1(ms["All"]), p1(ms["Pos"]), p1(ms["Neg"]), ""])
    b.finish()
    note(doc, "Note. Positives are data.gov records matched to datasets archived by the Data Rescue Project; "
              "negatives are sampled from the de-duplicated data.gov catalogue, either broadly (federal records "
              "without banned terms) or from the same publishing agencies as the positives. Agency = data.gov "
              "publisher; institution = parent organisation. A dataset series is the set of records sharing a "
              "normalised title after removing years, fiscal quarters, versions, months and US state names. "
              "Completeness features (license, periodicity, landing page) are presence indicators of the listed "
              "fields; text-derived features have no missing values.")


if __name__ == "__main__":
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Twips(12240), Twips(15840)  # US Letter, as in the paper
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1))
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(CELL_PT)
    st.paragraph_format.space_after = Pt(0)
    import os
    only = os.environ.get("ONLY")
    if only != "drp":
        gw_table(doc)
    if only != "gw":
        drp_table(doc)
    fix_settings_zoom(doc)
    doc.save(OUT)
    print(f"wrote {OUT}")
