#!/usr/bin/env python3
"""
Generate Aman Singh Bhadoriya's Project Exit / Handover Documentation
Outputs:
  1. Drone Detection Project Documentation.docx  (main handover Word doc)
  2. Drone Detection Project Documentation.pdf   (exact twin PDF via LibreOffice)

Location:
  /run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/
"""

import subprocess
from pathlib import Path
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
HDD_ROOT = Path("/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel")
OUT_DOCX = HDD_ROOT / "Drone Detection Project Documentation.docx"
FIGS_DIR = HDD_ROOT / "Reports" / "report_figures"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
DARK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x4B, 0x55, 0x63)
ACCENT = RGBColor(0x0F, 0x76, 0x6E)
HEX_NAVY = "1B365D"
HEX_SUBHEADER = "E8EEF5"
HEX_ZEBRA = "F7F9FC"
HEX_BORDER = "CBD5E1"
HEX_CALLOUT_BG = "F1F5F9"
HEX_WARN_BG = "FEF3C7"
HEX_WARN_BORDER = "D97706"

FONT_BODY = "Calibri"
FONT_CODE = "DejaVu Sans Mono"


# ---------------------------------------------------------------------------
# XML / STYLING HELPERS
# ---------------------------------------------------------------------------
def set_cell_shading(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=90, right=90):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color=HEX_BORDER):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:bottom w:val="single" w:sz="6" w:space="0" w:color="{HEX_NAVY}"/>'
        f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def prevent_row_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def repeat_header_row(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def add_page_number_footer(section):
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(0)

    r1 = p.add_run("Drone Detection Project Documentation  |  Aman Singh Bhadoriya  |  Page ")
    r1.font.name = FONT_BODY
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = MUTED

    fld1 = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="PAGE"/>')
    p._p.append(fld1)

    r2 = p.add_run(" of ")
    r2.font.name = FONT_BODY
    r2.font.size = Pt(8.5)
    r2.font.color.rgb = MUTED

    fld2 = parse_xml(f'<w:fldSimple {nsdecls("w")} w:instr="NUMPAGES"/>')
    p._p.append(fld2)


def add_header(section):
    section.different_first_page_header_footer = True
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = p.add_run("IDR — Drone Detection & Tracking  |  Project Exit & Handover Documentation")
    r.font.name = FONT_BODY
    r.font.size = Pt(8.5)
    r.font.color.rgb = MUTED
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="4" w:color="{HEX_BORDER}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)
    # Keep first page footer clean with page number too
    fp = section.first_page_footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = fp.add_run("Prepared by Aman Singh Bhadoriya  |  Project Exit Handover  |  December 22, 2026")
    fr.font.name = FONT_BODY
    fr.font.size = Pt(8.5)
    fr.font.color.rgb = MUTED


def add_bottom_rule(p, color=HEX_NAVY, sz="8"):
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'  <w:bottom w:val="single" w:sz="{sz}" w:space="3" w:color="{color}"/>'
        f'</w:pBdr>'
    )
    pPr.append(pBdr)


# ---------------------------------------------------------------------------
# CONTENT HELPERS
# ---------------------------------------------------------------------------
def h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = FONT_BODY
    r.font.size = Pt(13.5)
    r.font.color.rgb = NAVY
    add_bottom_rule(p, HEX_BORDER, sz="6")
    return p


def h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = FONT_BODY
    r.font.size = Pt(11)
    r.font.color.rgb = ACCENT
    return p


def h3(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = FONT_BODY
    r.font.size = Pt(10)
    r.font.color.rgb = DARK
    return p


def para(doc, parts, space_after=4.5, line_spacing=1.15):
    """parts can be a string or list of tuples: (text, bold, italic, code)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if isinstance(parts, str):
        r = p.add_run(parts)
        r.font.name = FONT_BODY
        r.font.size = Pt(10)
        r.font.color.rgb = DARK
    else:
        for item in parts:
            text = item[0]
            bold = item[1] if len(item) > 1 else False
            italic = item[2] if len(item) > 2 else False
            code = item[3] if len(item) > 3 else False
            r = p.add_run(text)
            r.bold = bold
            r.italic = italic
            r.font.name = FONT_CODE if code else FONT_BODY
            r.font.size = Pt(8.5 if code else 10)
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A) if code else DARK
    return p


def bullet(doc, lead_bold, text, level=0):
    p = doc.add_paragraph()
    indent = 0.28 + level * 0.22
    p.paragraph_format.left_indent = Inches(indent)
    p.paragraph_format.first_line_indent = Inches(-0.14)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.13
    sym = "•  " if level == 0 else "◦  "
    rs = p.add_run(sym)
    rs.font.name = FONT_BODY
    rs.font.size = Pt(9.5)
    rs.font.color.rgb = ACCENT if level == 0 else MUTED
    if lead_bold:
        rb = p.add_run(lead_bold)
        rb.bold = True
        rb.font.name = FONT_BODY
        rb.font.size = Pt(9.7)
        rb.font.color.rgb = DARK
    if isinstance(text, str):
        rt = p.add_run(text)
        rt.font.name = FONT_BODY
        rt.font.size = Pt(9.7)
        rt.font.color.rgb = DARK
    else:
        for item in text:
            t = item[0]
            b = item[1] if len(item) > 1 else False
            it = item[2] if len(item) > 2 else False
            cd = item[3] if len(item) > 3 else False
            r = p.add_run(t)
            r.bold = b
            r.italic = it
            r.font.name = FONT_CODE if cd else FONT_BODY
            r.font.size = Pt(8.2 if cd else 9.7)
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A) if cd else DARK
    return p


def callout(doc, title, body_lines, bg=HEX_CALLOUT_BG, border_color=HEX_NAVY):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.9)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.9)
    set_cell_shading(cell, bg)
    set_cell_margins(cell, top=80, bottom=80, left=140, right=120)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'  <w:left w:val="single" w:sz="20" w:space="0" w:color="{border_color}"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)
    prevent_row_split(tbl.rows[0])

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(2)
    rt = p0.add_run(title)
    rt.bold = True
    rt.font.name = FONT_BODY
    rt.font.size = Pt(9.5)
    rt.font.color.rgb = NAVY if border_color == HEX_NAVY else RGBColor(0x92, 0x40, 0x0E)

    for idx, line in enumerate(body_lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2 if idx < len(body_lines) - 1 else 0)
        p.paragraph_format.line_spacing = 1.12
        if isinstance(line, str):
            r = p.add_run(line)
            r.font.name = FONT_BODY
            r.font.size = Pt(9)
            r.font.color.rgb = DARK
        else:
            for item in line:
                t = item[0]
                b = item[1] if len(item) > 1 else False
                it = item[2] if len(item) > 2 else False
                cd = item[3] if len(item) > 3 else False
                r = p.add_run(t)
                r.bold = b
                r.italic = it
                r.font.name = FONT_CODE if cd else FONT_BODY
                r.font.size = Pt(7.8 if cd else 9)
                r.font.color.rgb = DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)


def code_block(doc, lines, title=None, font_pt=7.1):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.9)
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.9)
    set_cell_shading(cell, "F8FAFC")
    set_cell_margins(cell, top=55, bottom=55, left=100, right=100)
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'  <w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'  <w:left w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)
    prevent_row_split(tbl.rows[0])

    first = True
    if title:
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(title)
        r.bold = True
        r.font.name = FONT_BODY
        r.font.size = Pt(8.5)
        r.font.color.rgb = MUTED
        first = False

    for i, ln in enumerate(lines):
        p = cell.paragraphs[0] if (first and i == 0) else cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.04
        r = p.add_run(ln)
        r.font.name = FONT_CODE
        r.font.size = Pt(font_pt)
        r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)


def make_table(doc, headers, rows, col_widths, font_size=8.3, align_cols=None, bold_first_col=False, highlight_last_row=False):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    # Set explicit table width + grid
    total_w = sum(col_widths)
    tblPr = tbl._tbl.tblPr
    tblW = parse_xml(f'<w:tblW {nsdecls("w")} w:w="{int(total_w * 1440)}" w:type="dxa"/>')
    tblPr.append(tblW)
    tblLayout = parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>')
    tblPr.append(tblLayout)

    # Header row
    hrow = tbl.rows[0]
    repeat_header_row(hrow)
    prevent_row_split(hrow)
    for j, htxt in enumerate(headers):
        cell = hrow.cells[j]
        cell.width = Inches(col_widths[j])
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        set_cell_shading(cell, HEX_NAVY)
        set_cell_margins(cell, top=60, bottom=60, left=75, right=75)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        if align_cols and align_cols[j] == "center":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align_cols and align_cols[j] == "right":
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = p.add_run(htxt)
        r.bold = True
        r.font.name = FONT_BODY
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Body rows
    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        prevent_row_split(row)
        is_last_hl = highlight_last_row and (i == len(rows) - 1)
        bg = HEX_SUBHEADER if is_last_hl else (HEX_ZEBRA if i % 2 == 1 else None)
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            cell.width = Inches(col_widths[j])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            if bg:
                set_cell_shading(cell, bg)
            set_cell_margins(cell, top=42, bottom=42, left=75, right=75)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            if align_cols and align_cols[j] == "center":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif align_cols and align_cols[j] == "right":
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            if isinstance(val, tuple):
                txt, is_code = val
                r = p.add_run(txt)
                r.font.name = FONT_CODE if is_code else FONT_BODY
                r.font.size = Pt(font_size - 0.8 if is_code else font_size)
            else:
                r = p.add_run(str(val))
                r.font.name = FONT_BODY
                r.font.size = Pt(font_size)
            r.bold = is_last_hl or (bold_first_col and j == 0)
            r.font.color.rgb = DARK

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(3)
    return tbl


def add_figure(doc, img_path, width_in, caption):
    p = Path(img_path)
    if not p.exists():
        return
    pi = doc.add_paragraph()
    pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pi.paragraph_format.space_before = Pt(4)
    pi.paragraph_format.space_after = Pt(2)
    pi.paragraph_format.keep_with_next = True
    pi.add_run().add_picture(str(p), width=Inches(width_in))

    pc = doc.add_paragraph()
    pc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pc.paragraph_format.space_before = Pt(0)
    pc.paragraph_format.space_after = Pt(6)
    r = pc.add_run(caption)
    r.italic = True
    r.font.name = FONT_BODY
    r.font.size = Pt(8.5)
    r.font.color.rgb = MUTED


# ---------------------------------------------------------------------------
# MAIN BUILDER
# ---------------------------------------------------------------------------
def build_document():
    doc = docx.Document()

    # Page margins — Letter, 0.8 in left/right, 0.7 in top/bottom (6.9 in content width)
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.65)
    add_header(section)
    add_page_number_footer(section)

    # Set default Normal style
    normal = doc.styles["Normal"]
    normal.font.name = FONT_BODY
    normal.font.size = Pt(10)
    normal.font.color.rgb = DARK

    # =======================================================================
    # COVER / TOP TITLE BLOCK (Clean, matching reference doc feel)
    # =======================================================================
    pt = doc.add_paragraph()
    pt.paragraph_format.space_before = Pt(2)
    pt.paragraph_format.space_after = Pt(2)
    rt = pt.add_run("Drone Detection Project Documentation")
    rt.bold = True
    rt.font.name = FONT_BODY
    rt.font.size = Pt(22)
    rt.font.color.rgb = NAVY

    ps = doc.add_paragraph()
    ps.paragraph_format.space_before = Pt(0)
    ps.paragraph_format.space_after = Pt(6)
    rs = ps.add_run("Project Exit & Complete Engineering Handover — IDR Drone Detection & Tracking System")
    rs.font.name = FONT_BODY
    rs.font.size = Pt(11)
    rs.font.color.rgb = ACCENT
    add_bottom_rule(ps, HEX_NAVY, sz="12")

    make_table(
        doc,
        ["Detail", "Value"],
        [
            ["Prepared By", "Aman Singh Bhadoriya"],
            ["Project Name", "IDR — Drone Detection & Tracking (Counter-UAV / Air-to-Air Camera Feed)"],
            ["Active Work Period", "August 25, 2026 – October 27, 2026 (Handover finalized December 22, 2026)"],
            ["Main Handover Folder (HDD)", ("/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel", True)],
            ["GitHub Repository", ("https://github.com/amansingh-develops/Drone-Detection-Model.git", True)],
            ["Reference Document Followed", ("Utkarsh IDR/Drone Detection Project Documentation.docx", True)],
            ["Final Trained Model", ("Training_Results/Reannotation_V1_UAV/drone_training/yolo26s_drone/weights/best.pt", True)],
            ["Final Curated Dataset (HDD)", ("CuratedDataset/ (113,993 image-label pairs, incl. Uav2Uav blended Oct 24)", True)],
        ],
        [2.05, 4.85],
        font_size=8.6,
        bold_first_col=True,
    )

    # =======================================================================
    # 1. PROJECT INTRODUCTION
    # =======================================================================
    h1(doc, "1. Project Introduction")
    para(doc, [
        ("I joined the ", False),
        ("IDR Drone Detection & Tracking", True),
        (" project to take it forward from the earlier groundwork done by Utkarsh (whose files and exit documentation are saved in ", False),
        ("Utkarsh IDR/", False, False, True),
        (" on this same external HDD). The goal of this project is to build a reliable, real-time AI-based drone detection system that can run on a drone's own forward-looking camera feed to detect, track, and help intercept another drone in real-world conditions — including clear sky, complex backgrounds, birds flying in the same frame, and thermal infrared (IR) footage.", False),
    ])
    para(doc, "When I took over the project on August 25, 2026, I first reviewed the existing datasets, scripts, and constraints, and documented the starting plan in project_context.md. Four datasets were already available from Utkarsh's folder via symlinks inside newDatasets/ (Anti-UAV-RGBT-300, Anti_UAV_1, UAVDB_clean, Bird_vs_Drone_dataset, and UAVfly variants). On top of those, I downloaded and added several new datasets to fix bird false positives, improve multi-angle and distance coverage, and later add high-resolution air-to-air (drone-to-drone) footage.")

    h2(doc, "Key Engineering Decisions I Made at the Start")
    bullet(doc, "Model Choice — YOLO26s (not Nano, not YOLOv8/11): ", [
        ("I selected ", False), ("yolo26s.pt", False, False, True),
        (" (official COCO-pretrained Ultralytics checkpoint, ~9.95M parameters, 38.5 MB). Compared to YOLO26n, the Small variant gives roughly +6.3 mAP higher accuracy on COCO while still being light enough for edge hardware later. More importantly, YOLO26 uses ", False),
        ("ProgLoss + STAL", True),
        (" (small-target-aware label assignment) and an NMS-free end-to-end head, which directly helps with tiny distant drones and bird-vs-drone box confusion. I started from COCO-pretrained weights (transfer learning) instead of training from scratch or resuming Utkarsh's YOLOv8n weights, because different architectures are not weight-compatible.", False),
    ])
    bullet(doc, "One Combined Shuffled Dataset (No Chunked Training): ", "Earlier runs had shown that training datasets sequentially (one after another) causes catastrophic forgetting, where the model forgets earlier conditions while learning the newest one. So my strategy was to clean, standardize, deduplicate, and merge everything into a single shuffled dataset trained in one continuous pipeline.")
    bullet(doc, "Handling Birds as Negative Background Samples: ", "Instead of creating a separate 'bird' class, I removed bird bounding boxes and wiped pure bird images to empty (0-byte) label files. This teaches the detector explicitly that birds in the sky are background objects and should not trigger false drone alarms.")
    bullet(doc, "Why This Document Exists: ", [
        ("All files that were previously sitting only on my personal PC (", False),
        ("/home/aman-singh-bhadoriya/DroneDetectionDataset", False, False, True),
        (") — except the duplicate copy of the final dataset images/labels and the duplicate zip — have now been copied and organized into this HDD folder (", False),
        ("Aman@idr-DroneDetectionModel/", False, False, True),
        ("). So anyone taking over this project can unplug the HDD, open this document, and find every script, dataset, checkpoint, log, test image, video, and report in one place.", False),
    ])

    # =======================================================================
    # 2. COMPLETE WORK TIMELINE
    # =======================================================================
    h1(doc, "2. Complete Work Timeline")
    para(doc, "The table below combines my official work log (exported December 22, 2026) with all engineering sessions recorded in the project logs, Git history, and saved artifacts. There was no additional model or dataset work between October 28 and December 22, 2026 — only this final exit handover.")

    make_table(
        doc,
        ["Date (2026)", "Main Phase / Work Completed", "Key Output / Location on HDD"],
        [
            ["Aug 25", "Reviewed existing project, datasets, and constraints; finalized YOLO26s + single-dataset strategy.", ("project_context.md", True)],
            ["Sep 1", "Audited Anti_UAV_1 RGB (fixed 3 missing labels); extracted all 292,915 Anti-UAV thermal IR frames & labels.", ("DAILY_LOG1stSep.md, Scripts/extract_ir_frames.py", True)],
            ["Sep 10", "Cleaned Bird_vs_Drone & UAVDB_clean; standardized 4 multi-class sets; fixed 3 inverted bird-vs-drone sets; built MATLAB .mat extractor.", ("DAILY_LOG_Session2.md, Scripts/", True)],
            ["Sep 11", "Ran full 650-video Drone-detection-dataset-master extraction (203,328 frames); audited all 13 datasets (~753k pairs).", ("newDatasets/Drone-detection-dataset-master/, DAILY_LOG_Session2.md", True)],
            ["Sep 18", "Built 3-layer SSIM keyframe curation engine; reduced 753,437 redundant video frames to 103,992 curated pairs (-86.2%).", ("Scripts/curate_keyframes.py, CuratedDataset/, DAILY_LOG_Session3.md", True)],
            ["Sep 22–23", "Audited image resolutions, box sizes, and augmentation needs on all 71,552 train images; disabled mosaic & scale for tiny targets.", ("Scripts/audit_resolution_and_boxes.py, audit_augmentation_needs.py", True)],
            ["Sep 29 – Oct 6", "Resolved HDD symlink constraints; built packaging script; copied curated dataset (103,992 pairs) as real files to local NVMe SSD.", ("Scripts/package_for_kaggle.py", True)],
            ["Oct 7", "Uploaded dataset to Kaggle; created GitHub repo and pushed training notebook and script.", ("kaggle_drone_yolo26s_training.ipynb\nkaggle_drone_yolo26s_training.py", True)],
            ["Oct 8–9", "Ran Training Session 1 (3-class: drone/heli/airplane) on Kaggle T4 for 38 epochs (11.39 h); tested outputs & spotted class imbalance.", ("Training_Results/V1Result_3Class/, Evaluation_and_Testing/detected_samples/", True)],
            ["Oct 10–11", "Refactored labels into single unified UAV class (class 0); uploaded updated dataset to Kaggle; ran Session 2 for 38 epochs (11.50 h).", ("Scripts/remap_to_uav_class.py, Training_Results/Reannotation_V1_UAV/", True)],
            ["Oct 12–13", "Audited 100-epoch vs 50-epoch literature; fixed Kaggle silent log hang & nc=3 vs nc=1 resume crash; added MLOps logger.", ("Logs/Kaggle_Training_Logs/, Git commits 75527be–bdcf64b", True)],
            ["Oct 21", "Inspected new 4K Uav2Uav dataset (10,001 VOC XML pairs); wrote blend script for HDD symlink + PC physical copy.", ("newDatasets/Uav2Uav/, Scripts/blend_uav2uav_dataset.py", True)],
            ["Oct 24", "Blended Uav2Uav into CuratedDataset (103,992 → 113,993 pairs); started preparing mentor evaluation report.", ("CuratedDataset/, Evaluation_and_Testing/uav2uav_blended_verified_grid.jpg", True)],
            ["Oct 26–27", "Built test web app & full 66-image + video benchmark; compared against Aradhana & Utkarsh models; generated 15-page PDF report.", ("Evaluation_and_Testing/, Reports/YOLO26s_UAV_Defense_Evaluation_Report.pdf", True)],
            ["Dec 22", "Copied all PC-only project resources into structured HDD folders and wrote this complete exit documentation.", ("Drone Detection Project Documentation.docx / .pdf", True)],
        ],
        [0.85, 3.35, 2.70],
        font_size=7.4,
    )

    # =======================================================================
    # 3. INITIAL DATASETS & SEPTEMBER 1 WORK
    # =======================================================================
    h1(doc, "3. Anti-UAV RGB Repair and Thermal IR Extraction (September 1, 2026)")
    para(doc, "At this stage, I first defined a clear 3-class label standard across the whole project so every dataset would follow the same numbering before merging:")
    bullet(doc, "Class 0 — ", "drone (UAVs, quadcopters, multirotors, fixed-wing drones)")
    bullet(doc, "Class 1 — ", "helicopter")
    bullet(doc, "Class 2 — ", "airplane")
    bullet(doc, "Negative backgrounds — ", "birds, insects, clouds, trees, and empty frames stored as empty (0-byte) .txt label files")
    para(doc, "This 3-class scheme was later collapsed to a single unified UAV class on October 10, 2026 after real-world testing of Session 1 showed class imbalance (explained in Section 8).")

    h2(doc, "3.1 Anti_UAV_1 (Visible RGB Stream)")
    para(doc, [
        ("Folder location: ", True),
        ("newDatasets/Anti_UAV_1/", False, False, True),
        (" (symlink pointing to ", False),
        ("Utkarsh IDR/Anti_UAV_1/", False, False, True),
        ("). I scanned all 200,368 image and label files across the train and val splits. During the scan, I found ", False),
        ("3 missing consecutive training labels", True),
        (" (frames ", False), ("000410", False, False, True), (", ", False), ("000411", False, False, True), (", and ", False), ("000412", False, False, True),
        ("). Instead of dropping them, I reconstructed them using sub-pixel linear coordinate interpolation between ground-truth frames ", False),
        ("000409", False, False, True), (" and ", False), ("000413", False, False, True),
        (". After repair and updating ", False), ("data.yaml", False, False, True),
        (", the RGB stream had ", False), ("142,106 train + 58,262 val = 200,368 pairs", True), (" with zero missing or orphaned files.", False),
    ])

    h2(doc, "3.2 Anti_UAV_1 / IR_dataset (Thermal Infrared Stream)")
    para(doc, [
        ("Utkarsh had already extracted the IR frames in his folder, but the thermal pipeline had not been converted into paired YOLO training labels. I wrote ", False),
        ("Scripts/extract_ir_frames.py", False, False, True),
        (" (216 lines) to extract ", False), ("infrared.mp4", False, False, True),
        (" from all 318 thermal video sequences inside ", False), ("newDatasets/Anti-UAV-RGBT-300/{train,val,test}", False, False, True),
        (". Key features built into the script:", False),
    ])
    bullet(doc, "Resume-safe: ", "Skips frames that were already extracted, so I could safely re-run it after my laptop went to sleep mid-extraction.")
    bullet(doc, "Only drone-present frames: ", "Frames where exist[i] == 0 were skipped to avoid filling the dataset with empty thermal clutter.")
    bullet(doc, "Coordinate boundary clamping: ", "All converted YOLO bounding boxes are clamped inside [0, 1] with JPEG quality optimization.")
    bullet(doc, "Verified extraction counts: ", "148,189 train + 60,548 val + 84,178 test = 292,915 paired thermal images and labels (0 zero-byte corrupt files, 0 corrupt JPEGs, 0 sequence gaps). I also plotted 4 random bounding boxes on thermal heat signatures to visually confirm alignment.")
    para(doc, [("Full log saved at: ", True), ("DAILY_LOG1stSep.md", False, False, True)])

    # =======================================================================
    # 4. DATASET CLEANING, FIXING & VIDEO EXTRACTION (SEP 10-11)
    # =======================================================================
    h1(doc, "4. Dataset Cleaning, Standardization, and Video Extraction (September 10–11, 2026)")
    para(doc, "Over September 10 and 11, I cleaned every existing dataset, fixed major labeling bugs, extracted 650 surveillance videos from a newly added master dataset, and ran a full audit across all 13 datasets (~753,000 image-label pairs). Full logs are saved in DAILY_LOG_Session2.md.")

    h2(doc, "4.1 Bird_vs_Drone_dataset — Polygon Conversion & Bird Label Wipe")
    para(doc, [
        ("Script: ", True), ("Scripts/fix_bird_vs_drone_dataset.py", False, False, True),
        ("  |  Dataset: ", True), ("newDatasets/Bird_vs_Drone_dataset/", False, False, True),
    ])
    bullet(doc, "Problems found: ", "First, bird labels (BTR, BV, BT) were previously tagged as class 0 ('drone'), which would actively teach the model to detect birds as drones. Second, 13,851 labels were multi-point polygon segmentation masks instead of standard YOLO bounding boxes.")
    bullet(doc, "Fixes applied: ", "Converted all drone polygons (DTR, DV, DT) into normalized YOLO bounding boxes [0 xc yc w h], wiped all 8,451 bird annotation files to empty (0-byte) negative background labels, and aligned data.yaml to the 3-class standard.")
    bullet(doc, "Final counts: ", "18,323 train (10,934 drones / 35,227 boxes + 7,389 bird negatives) + 1,740 val (1,039 drones + 701 bird negatives) + 889 test (528 drones + 361 bird negatives) = 20,952 verified pairs. Visually checked via Scripts/verification_and_tests/verify_bird_vs_drone_samples.py.")

    h2(doc, "4.2 UAVDB_clean — Quarantining Unmatched Files & Visual Check")
    para(doc, [
        ("Script: ", True), ("Scripts/clean_uavdb_dataset.py", False, False, True),
        ("  |  Dataset: ", True), ("newDatasets/UAVDB_clean/", False, False, True),
    ])
    bullet(doc, "Problems found: ", "Train split had 1,963 unannotated images and 2,298 orphaned labels; val split had 87 unannotated images and 81 orphaned labels (2,050 unannotated images + 2,379 orphaned labels total). All labels were also in polygon format.")
    bullet(doc, "Fixes applied: ", "Moved all unmatched files safely into UAVDB_clean/quarantine/ (never deleted blindly) and converted the remaining 3,572 polygon annotations to YOLO bounding boxes. Final paired count: 1,022 train + 2,550 val = 3,572 pairs.")
    bullet(doc, "Why quarantine mattered: ", "Using Scripts/verification_and_tests/inspect_quarantine_samples.py, I visually inspected random quarantined images and confirmed they actually contained real flying drones with missing labels. Keeping them out prevented the model from being punished for detecting real drones.")

    h2(doc, "4.3 Standardizing Multi-Class Datasets")
    para(doc, [
        ("Script: ", True), ("Scripts/standardize_multiclass_datasets.py", False, False, True),
        ("  |  Verification: ", True), ("Scripts/verification_and_tests/verify_multiclass_samples.py", False, False, True),
    ])
    para(doc, "I standardized DataSet1 (4,834 pairs), DroneImages-YOLO26 (4,834 raw; 4,374 unique in curation), Drones Detection.v6i.yolo26 (1,015 pairs), and DataSet2-A (6,229 raw / 5,564 audited in Session 2). Every class was mapped to 0: drone, 1: helicopter, 2: airplane, and bird annotations were stripped so bird-only frames became 0-byte negative background files.")

    h2(doc, "4.4 Fixing Class Inversion in New Bird-vs-Drone Datasets")
    para(doc, [
        ("Script: ", True), ("Scripts/fix_new_bird_drone_datasets.py", False, False, True),
        ("  |  Verification: ", True), ("Scripts/verification_and_tests/verify_new_bird_drone_samples.py", False, False, True),
    ])
    para(doc, "When I inspected three newly added Roboflow datasets — drone-vs-bird.v1i.yolo26 (1,967 pairs), DroneVSbirds-YOLO26 (2,920 pairs), and DroneVSbirds2-YOLO26 (1,302 thermal IR pairs) — I discovered a critical class inversion: class 0 was actually 'bird' and class 1 was 'drone'. If I had merged them blindly, it would have poisoned the entire dataset. The script flipped all class 1 drone boxes to class 0 and wiped bird annotations to 0-byte negatives.")

    h2(doc, "4.5 Drone-detection-dataset-master (650 Surveillance Videos → YOLO)")
    para(doc, [
        ("Script: ", True), ("Scripts/extract_drone_detection_master.py", False, False, True),
        ("  |  Dataset: ", True), ("newDatasets/Drone-detection-dataset-master/", False, False, True),
    ])
    para(doc, "This Halmstad multi-sensor dataset contained 650 videos (365 Thermal IR + 285 Visible RGB) annotated in MATLAB groundTruth .mat files (covering DRONE, HELICOPTER, AIRPLANE, and BIRD). To decode MATLAB MCOS objects directly in Python, I installed and verified mcos-decoder and wrote a dry-run test script (Scripts/verification_and_tests/test_video_extraction.py) before launching the full extraction.")
    bullet(doc, "Zero data leakage splitting: ", "Videos were split at the sequence ID level (70% train / 15% val / 15% test → 455 train / 98 val / 97 test sequences across all 8 category strata), so consecutive frames from the same video never appear in both train and val.")
    bullet(doc, "Full 1:1 native frame rate: ", "Kept full frame rate during extraction to preserve real motion blur, banking angles, and video dynamics (later deduplicated properly via SSIM in Session 3).")
    bullet(doc, "Unexpected shutdown recovery: ", "My system shut down unexpectedly mid-extraction on September 11. Because the script was resume-safe, I verified what had already been written and resumed cleanly from where it stopped without losing progress.")
    bullet(doc, "Final extracted counts: ", "203,328 frames (142,213 train / 30,682 val / 30,433 test) with 159,536 target bounding boxes and 43,792 negative background frames (bird flights and target-absent frames). Visually verified with Scripts/verification_and_tests/verify_extracted_master_samples.py.")

    h2(doc, "4.6 Full Multi-Dataset Audit (All 13 Datasets)")
    para(doc, [
        ("Script: ", True), ("Scripts/audit_all_datasets_label_scheme.py", False, False, True),
        (" scanned all 13 datasets (over 753,000 image-label pairs) and confirmed: 100% 1:1 image-label parity, 0 lingering polygon segmentations, all coordinates clamped to [0, 1], 56,128 negative background samples (0-byte files), and every data.yaml aligned to nc: 3 (drone, helicopter, airplane).", False),
    ])

    # =======================================================================
    # 5. SSIM KEYFRAME CURATION (SEP 18)
    # =======================================================================
    h1(doc, "5. Eliminating Video Redundancy & Keyframe Curation (September 18, 2026)")
    para(doc, "After auditing all 753,437 frames, I realized training directly on the raw dataset would have caused three big problems: (1) over 85% of the images came from continuous surveillance videos where hovering drones repeat almost the exact same frame thousands of times, leading to heavy overfitting; (2) static drone videos outnumbered helicopters and airplanes by roughly 100:1; and (3) training on 753k images would take over 120 GPU hours per run, making free-tier Kaggle (30 hrs/week) completely impossible.")

    para(doc, [
        ("To solve this, I wrote and ran ", False),
        ("Scripts/curate_keyframes.py", False, False, True),
        (" (34 KB, ~61.1 minutes runtime, logged in ", False),
        ("DAILY_LOG_Session3.md", False, False, True),
        (" and ", False),
        ("CuratedDataset/curation_report.txt", False, False, True),
        ("). It uses a 3-layer approach:", False),
    ])
    bullet(doc, "Layer 1 — Motion-Aware SSIM Deduplication (video sets): ", "Groups consecutive frames by video sequence ID, resizes each frame to 128×128 grayscale, and computes the Structural Similarity Index (SSIM). Any frame with SSIM >= 0.92 compared to the last kept keyframe is dropped as redundant. Guardrails keep a minimum of 5 keyframes and a maximum of 600 keyframes per sequence so entry/exit motion is kept while long hovering videos cannot dominate.")
    bullet(doc, "Layer 2 — 100% Preservation (static photo sets): ", "Still-image datasets (Bird_vs_Drone, DataSet1, DataSet2-A, DroneImages-YOLO26, DroneVSbirds*, etc.) were kept at 100% with zero frames dropped.")
    bullet(doc, "Layer 3 — Symlinked Output + YOLO YAML: ", "Built CuratedDataset/ using symlinks so it initially used 0 GB of extra disk space on the HDD, and generated CuratedDataset/data.yaml.")

    make_table(
        doc,
        ["Dataset Name", "Type / Modality", "Raw Frames", "Curated", "Reduction"],
        [
            ["Anti_UAV_1_RGB", "Video (Visible RGB)", "200,368", "15,593", "-92.2%"],
            ["Anti_UAV_1_IR", "Video (Thermal IR)", "292,915", "35,832", "-87.8%"],
            ["Drone_Detection_Master", "Video (RGB + IR)", "203,328", "7,393", "-96.4%"],
            ["UAVfly_Labeled", "Video (DJI Drone)", "9,661", "1,222", "-87.4%"],
            ["UAVDB_clean", "Video (Air-to-Air)", "3,572", "359", "-89.9%"],
            ["Bird_vs_Drone", "Static (RGB + Negatives)", "20,952", "20,952", "0.0%"],
            ["DataSet2-A", "Static (RGB)", "6,229", "6,229", "0.0%"],
            ["DataSet1", "Static (Multi-Class)", "4,834", "4,834", "0.0%"],
            ["DroneImages-YOLO26", "Static (Multi-Class)", "4,374", "4,374", "0.0%"],
            ["DroneVSbirds-YOLO26", "Static (RGB + Negatives)", "2,920", "2,920", "0.0%"],
            ["drone-vs-bird-v1i", "Static (RGB + Negatives)", "1,967", "1,967", "0.0%"],
            ["DroneVSbirds2-YOLO26", "Static (Thermal IR Negs)", "1,302", "1,302", "0.0%"],
            ["Drones_Detection_v6i", "Static (Multi-Class)", "1,015", "1,015", "0.0%"],
            ["TOTAL (Pre-Uav2Uav Blend)", "71,552 tr / 16,322 val / 16,118 test", "753,437", "103,992", "-86.2%"],
        ],
        [1.95, 2.05, 1.0, 0.95, 0.95],
        font_size=7.9,
        align_cols=["left", "left", "right", "right", "right"],
        highlight_last_row=True,
    )
    para(doc, "Before class consolidation, this 103,992-image curated dataset contained 104,903 drone boxes, 6,219 helicopter boxes, and 4,870 airplane boxes, plus over 20,000 negative background images (birds, clouds, trees, and empty sky).")

    # =======================================================================
    # 6. RESOLUTION, BOX SCALE & AUGMENTATION AUDITS (SEP 22-23)
    # =======================================================================
    h1(doc, "6. Resolution, Bounding Box, and Augmentation Audits (September 22–23, 2026)")
    para(doc, "Before writing the final training notebook, I did not want to blindly turn on default YOLO augmentations (like mosaic or heavy scaling) without checking the real numbers inside my dataset. I ran two dedicated audits on CuratedDataset/.")

    h2(doc, "6.1 Resolution & Box Scale Audit")
    para(doc, [
        ("Script: ", True), ("Scripts/audit_resolution_and_boxes.py", False, False, True),
        ("  |  Output JSON: ", True), ("CuratedDataset/resolution_audit_results.json", False, False, True),
    ])
    para(doc, "Audited 6,000 images (7,378 bounding boxes, 952 empty backgrounds):")
    bullet(doc, "Top native resolutions: ", "640×640 (39.82%), 640×512 thermal (30.05%), 1920×1080 Full HD (18.87%), 1280×720 HD (4.25%), 320×256 thermal (4.18%), and 3840×2160 4K (0.55%).")
    bullet(doc, "Object size at imgsz=640: ", "COCO-small (<32 px): 19.67% (1,451 boxes); tiny (<16 px): 0.99% (73 boxes); sub-8 px: 0.27% (20 boxes); medium (32–96 px): 36.03%; large (>96 px): 44.31%. Median native box size was 94.97 px.")
    bullet(doc, "Object size at imgsz=1024: ", "COCO-small dropped to just 2.75%, but 640×640 was chosen for initial training speed and balanced GPU memory on Kaggle T4 (with SAHI slicing reserved for 4K feeds at deployment).")

    h2(doc, "6.2 Targeted Augmentation Audit (All 71,552 Training Images)")
    para(doc, [
        ("Script: ", True), ("Scripts/audit_augmentation_needs.py", False, False, True),
        ("  |  Output JSON: ", True), ("CuratedDataset/augmentation_audit_report.json", False, False, True),
    ])
    bullet(doc, "Image types (1 read error skipped): ", "standard_640: 52,107 | fullhd_1080p: 12,745 | hd_1280: 3,386 | thermal_IR: 2,893 | uhd_4k: 420.")
    bullet(doc, "Class distribution (before UAV merge): ", "drone_only: 52,215 | background_negative: 11,561 | helicopter_only: 4,206 | airplane_only: 3,553 | multi_class: 16.")
    bullet(doc, "Key finding — why I disabled mosaic=0.0 and scale=0.0: ", "23.71% of training images (16,963) already contained small or tiny objects (<32 px), and 2,893 were thermal IR frames that should not receive aggressive HSV color jitter. Turning on default 4-image mosaic would shrink tiny distant drones below the YOLO P3 (stride 8) feature floor, hurting real-world long-range detection. I also intentionally kept close-up drone images in the dataset alongside distant ones so the model handles both long-range approach and close interception. So in training I kept mosaic=0.0, scale=0.0, copy_paste=0.0, mixup=0.0, perspective=0.0, and used gentle flips (fliplr=0.5, flipud=0.3), small rotation (degrees=5.0), translate=0.1, erasing=0.3, and mild HSV (h=0.01, s=0.15, v=0.25).")

    # =======================================================================
    # 7. PACKAGING TO PC SSD & KAGGLE SETUP (SEP 29 - OCT 7)
    # =======================================================================
    h1(doc, "7. Packaging to Local SSD and Kaggle Setup (September 29 – October 7, 2026)")
    para(doc, "Because my HDD held symlinked files (and reading 100k+ small images over USB HDD causes severe GPU idle time, just like Utkarsh experienced), I needed to materialize the curated dataset into real standalone files inside one clean folder before uploading to Kaggle.")
    bullet(doc, "Packaging script: ", [
        ("Wrote ", False), ("Scripts/package_for_kaggle.py", False, False, True),
        (" with 3-attempt USB I/O retry logic, resume-safe file-size checking, and controlled worker threads (default 4) to prevent mechanical HDD thrashing. It copied all 103,992 images and labels into my PC NVMe SSD at ", False),
        ("/home/aman-singh-bhadoriya/DroneDetectionDataset/", False, False, True),
        (" (completed October 6, 2026; ~20 GB total after the later Uav2Uav blend).", False),
    ])
    bullet(doc, "GitHub & Kaggle setup (Oct 7): ", [
        ("Created the GitHub repository ", False), ("https://github.com/amansingh-develops/Drone-Detection-Model.git", False, False, True),
        (" and pushed the production training notebook and script (", False), ("kaggle_drone_yolo26s_training.ipynb", False, False, True),
        (" and ", False), ("kaggle_drone_yolo26s_training.py", False, False, True),
        ("). Uploaded the curated dataset to Kaggle as ", False),
        ("amansinghbhadoriyads/drone-detection-curated-dataset", False, False, True),
        (". (Direct API upload from terminal was too slow, so I uploaded manually through the browser.)", False),
    ])
    para(doc, [("Kaggle config/metadata files saved at: ", True), ("Training_Results/Kaggle_Configs/", False, False, True)])

    # =======================================================================
    # 8. TRAINING RUNS (OCT 8-11)
    # =======================================================================
    h1(doc, "8. Model Training Runs on Kaggle T4 (October 8–11, 2026)")
    para(doc, "Both full training sessions were executed on Kaggle Tesla T4 GPUs using yolo26s.pt (9.95M params, 38.5 MB EMA checkpoint) at imgsz=640, optimizer=SGD (lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, cos_lr=True, warmup_epochs=3.0), AMP=True, workers=4, and save_period=5. Setting batch=-1 auto-tuned to batch=23 on the T4 GPU. Both runs trained on the 103,992-pair curated dataset (before Uav2Uav was blended on Oct 24).")

    h2(doc, "8.1 Training Run 1 — 3-Class Baseline (October 8–9, 2026)")
    para(doc, [
        ("Dataset: ", True), ("amansinghbhadoriyads/drone-detection-curated-dataset", False, False, True),
        (" (nc=3: drone, helicopter, airplane)  |  Results folder: ", True),
        ("Training_Results/V1Result_3Class/", False, False, True),
    ])
    para(doc, "Run 1 ran for 38 epochs in 11.39 hours (41,022 seconds) before hitting Kaggle's ~12-hour session limit. On October 9, I tested best.pt on real-world images (16 saved visual test outputs are in Evaluation_and_Testing/detected_samples/, including screenshots, birds, IR, and RGB frames). Testing revealed noticeable output misalignment and weak class confidence caused by heavy class imbalance between drones (~105k boxes) vs helicopters (~6.2k) and airplanes (~4.9k). For our actual defense/counter-UAV goal, we only needed to know whether an aerial target is a UAV or not — splitting it into 3 imbalanced classes was actively hurting detection.")

    h2(doc, "8.2 Class Refactor to Unified 'UAV' & Training Run 2 (October 10–11, 2026)")
    para(doc, [
        ("On October 10, I wrote ", False), ("Scripts/remap_to_uav_class.py", False, False, True),
        (" to collapse all three classes (0: drone, 1: helicopter, 2: airplane) into a single unified class ", False),
        ("0: UAV", True),
        (" across every label file while keeping all empty negative bird/background files untouched (verified in a 10% sample of 11,401 label files: 1,392 empty, 12,649 boxes, 100% class 0). I updated all .yaml files, uploaded the updated dataset to Kaggle as ", False),
        ("amansinghbhadoriyads/updatedannotation-dataset", False, False, True),
        (", and launched Session 2 (", False), ("Training_Results/Reannotation_V1_UAV/", False, False, True),
        ("). Session 2 completed 38 epochs in 11.50 hours (41,406.9 seconds) and delivered a massive jump across every metric:", False),
    ])

    make_table(
        doc,
        ["Epoch", "Run 1 mAP@50", "Run 1 mAP@50-95", "Run 2 P", "Run 2 R", "Run 2 mAP@50", "Run 2 mAP@50-95", "Run 2 Val Box / Cls"],
        [
            ["1", "83.45%", "47.79%", "93.31%", "90.34%", "94.31%", "52.50%", "1.5628 / 0.7055"],
            ["5", "82.08%", "44.76%", "93.76%", "92.51%", "94.72%", "52.78%", "1.5783 / 0.7215"],
            ["10", "87.97%", "48.23%", "94.74%", "93.22%", "95.35%", "54.22%", "1.5075 / 0.6399"],
            ["15", "88.43%", "47.97%", "94.89%", "93.18%", "95.63%", "54.62%", "1.4854 / 0.6028"],
            ["20", "88.45%", "48.11%", "94.96%", "93.22%", "95.68%", "54.93%", "1.4775 / 0.5902"],
            ["25", "89.17%", "48.61%", "95.38%", "93.57%", "95.76%", "55.10%", "1.4758 / 0.5724"],
            ["30", "89.12%", "48.86%", "95.61%", "93.62%", "95.76%", "55.14%", "1.4747 / 0.5576"],
            ["32", "89.28%", "49.29%", "95.66%", "93.70%", "95.84%", "55.28%", "1.4722 / 0.5512"],
            ["35", "89.58%", "49.38%", "95.71%", "93.80%", "95.90%", "55.45%", "1.4766 / 0.5437"],
            ["38 (best)", "89.68%", "49.62%", "95.69%", "93.94%", "95.94%", "55.62%", "1.4764 / 0.5388"],
        ],
        [0.65, 0.85, 0.90, 0.68, 0.68, 0.85, 0.92, 1.37],
        font_size=7.6,
        align_cols=["center", "right", "right", "right", "right", "right", "right", "center"],
        highlight_last_row=True,
    )
    para(doc, [
        ("Overall Gain (Run 1 → Run 2 at Epoch 38): ", True),
        ("Precision ", False), ("86.13% → 95.69% (+9.56%)", True),
        ("  |  Recall ", False), ("86.33% → 93.94% (+7.61%)", True),
        ("  |  mAP@50 ", False), ("89.68% → 95.94% (+6.26%)", True),
        ("  |  mAP@50-95 ", False), ("49.62% → 55.62% (+6.00%)", True),
        (". All epoch checkpoints (epoch0, 5, 10, 15, 20, 25, 30, 35, best.pt, last.pt) are saved inside both ", False),
        ("Training_Results/V1Result_3Class/", False, False, True),
        (" and ", False),
        ("Training_Results/Reannotation_V1_UAV/", False, False, True), (".", False),
    ])

    callout(
        doc,
        "IMPORTANT HANDOVER NOTE — Actual Checkpoint Metadata Inside best.pt",
        [
            [("When inspecting the saved ", False), (".pt", False, False, True), (" files directly with PyTorch, I verified that even though the Run 2 dataset labels were collapsed to class ", False), ("0", True), (", the ", False), ("dataset.yaml", False, False, True), (" generated inside that Oct 10 Kaggle run still had ", False), ("nc: 3", True), (" (", False), ("names: {0: 'drone', 1: 'helicopter', 2: 'airplane'}", False, False, True), ("). Because of this, classes 1 and 2 received zero training boxes and the final ", False), ("Reannotation_V1_UAV/.../best.pt", False, False, True), (" technically still has a 3-class head (outputting class 0 as 'drone').", False)],
            [("In all evaluation scripts and PDF reports, class 0 is displayed as ", False), ("UAV", True), (". If you resume training using the updated ", False), ("nc=1", False, False, True), (" notebook, do NOT force strict ", False), ("RESUME", False, False, True), (" — use ", False), ("TRANSFER_LEARNING", False, False, True), (" mode inside ", False), ("kaggle_drone_yolo26s_training.py", False, False, True), (" so the detection head cleanly adapts from 3 classes to 1 class.", False)],
        ],
        bg=HEX_WARN_BG,
        border_color=HEX_WARN_BORDER,
    )

    add_figure(doc, FIGS_DIR / "session_comparison.png", 6.4, "Figure 1: Session 1 (3-class) vs. Session 2 (collapsed class-0 UAV) validation metric progression over 38 epochs.")
    add_figure(doc, FIGS_DIR / "loss_curves.png", 6.4, "Figure 2: Session 2 training and validation loss curves showing plateau after Epoch 32 (min val/box_loss = 1.4722).")

    # =======================================================================
    # 9. CHECKPOINT DEBUGGING & 50-EPOCH DECISION (OCT 12-13)
    # =======================================================================
    h1(doc, "9. Checkpoint Resume Debugging & 50-Epoch Decision (October 12–13, 2026)")
    para(doc, "On October 12, when preparing to continue training past Epoch 38, I checked whether setting epochs=100 actually made sense scientifically. After auditing the loss curves alongside transfer learning and UAV detection papers (Jiang et al., Anti-UAV; Coluccia et al., Drone-vs-Bird; He et al., Rethinking ImageNet Pre-training), I realized that 100 epochs is unnecessary when fine-tuning a COCO-pretrained YOLO26s model on ~71.5k images. At batch=23 (~3,110 steps/epoch), 38 epochs is already ~118,000 optimizer updates, and validation mAP@50 only improved by +0.19% over the final 12 epochs (Ep 26–38). I updated the target to 50 epochs in Git commit 77a4756.")

    para(doc, "On October 13, I hit two practical Kaggle resume issues and fixed both in the codebase (saved logs are in Logs/Kaggle_Training_Logs/download.txt and notebook83e46325e8.log — both files are identical, 1.16 MB):")
    bullet(doc, "1. Silent 7-hour log hang on Kaggle T4×2: ", "The notebook appeared frozen with no live epoch logs printed. I fixed this by enforcing single GPU device='cuda:0' (commit 0f8456c) and adding a live flushed epoch/batch progress callback logger (commits 374b4e4 and bdcf64b).")
    bullet(doc, "2. RuntimeError size mismatch crash (download.txt lines 230–242): ", [
        ("Attempting to strict-resume ", False), ("Reannotation-resultsV1/.../last.pt", False, False, True),
        (" (which had ", False), ("nc=3", False, False, True),
        (" in its head) after the notebook had been updated to ", False), ("nc=1", False, False, True),
        (" threw ", False), ("size mismatch for model.23.cv3.0.2.weight: torch.Size([3, 128, 1, 1]) vs torch.Size([1, 128, 1, 1])", False, False, True),
        (". I fixed ", False), ("kaggle_drone_yolo26s_training.py", False, False, True),
        (" (commit ", False), ("bdcf64b", False, False, True),
        (") with deterministic checkpoint auto-inspection: ", False),
        ("RESUME", True), (" if checkpoint and YAML both have 1 class, or ", False),
        ("TRANSFER_LEARNING", True), (" if the checkpoint has 3 classes and the dataset has 1 class.", False),
    ])

    # =======================================================================
    # 10. UAV2UAV 4K DATASET BLEND (OCT 21-24)
    # =======================================================================
    h1(doc, "10. Blending the New Uav2Uav 4K Dataset (October 21–24, 2026)")
    para(doc, [
        ("On October 21, I received a new high-resolution air-to-air drone dataset (4K UHD, 3840×2160) in two OneDrive archives (kept at HDD root as ", False),
        ("OneDrive_1_10-16-2026.zip", False, False, True), (" [13.4 GB images] and ", False),
        ("OneDrive_1_10-16-2026 (1).zip", False, False, True), (" [6.3 MB Pascal VOC XMLs]) and extracted into ", False),
        ("newDatasets/Uav2Uav/", False, False, True), (":", False),
    ])
    bullet(doc, "Sequence 010: ", "3,088 JPG images + 3,088 XML annotations")
    bullet(doc, "Sequence 020: ", "6,913 JPG images + 6,913 XML annotations")
    bullet(doc, "Total new data: ", "10,001 air-to-air UAV image-annotation pairs (labeled 'UAV' in XML)")
    para(doc, [
        ("I wrote ", False), ("Scripts/blend_uav2uav_dataset.py", False, False, True),
        (" (332 lines) to parse the Pascal VOC XML bounding boxes, normalize them to YOLO class ", False),
        ("0", False, False, True),
        (", apply a temporal zero-leakage 70/15/15 split per sequence, symlink images into HDD ", False),
        ("CuratedDataset/", False, False, True),
        (", copy physical files into the PC SSD dataset, and save a visual verification grid (", False),
        ("Evaluation_and_Testing/uav2uav_blended_verified_grid.jpg", False, False, True),
        ("). When executed on October 24, it added ", False),
        ("7,000 train + 1,499 val + 1,502 test = 10,001 pairs", True),
        (", bringing the final blended dataset to ", False),
        ("113,993 pairs (78,552 train / 17,821 val / 17,620 test)", True),
        (". Note that ", False), ("Reannotation_V1_UAV/.../best.pt", False, False, True),
        (" has NOT been trained on these 10,001 new Uav2Uav images yet — they are staged and ready for the next training run.", False),
    ])

    # =======================================================================
    # 11. TESTING, PEER COMPARISON & FINAL REPORT (OCT 24-27)
    # =======================================================================
    h1(doc, "11. Testing, Peer Comparison, and Evaluation Report (October 24–27, 2026)")
    para(doc, "To verify real-world performance beyond internal validation metrics, I built a live testing tool, assembled a dedicated out-of-domain test folder, benchmarked my model head-to-head against both teammates' models (Aradhana and Utkarsh), and produced a full 15-page PDF evaluation report.")

    bullet(doc, "Interactive Web/Desktop Test App: ", [
        ("Evaluation_and_Testing/test_detector.py", False, False, True),
        (" (59 KB) — supports laptop webcam, IP camera streams, image upload, and full video detection with H.264 MP4 output (processed videos saved in ", False),
        ("Evaluation_and_Testing/runs/web_results/", False, False, True), (").", False),
    ])
    bullet(doc, "Dedicated Test Corpus: ", [
        ("Evaluation_and_Testing/Test_Images/", False, False, True),
        (" — 66 diverse real-world images (23 tactical UAVs/swarms/desert, 22 air-to-air/helicopter/airplane, 12 bird confusers, 9 ", False),
        ("ComplexBG", False, False, True),
        (" high-clutter scenes) plus 1 full flight video (", False),
        ("Video/droneVideo.mp4", False, False, True),
        (", 848×480, 858 frames, 30.0 FPS, 28.6 seconds).", False),
    ])
    bullet(doc, "Peer Models Compared Against: ", [
        ("Aradhana's model at ", False),
        ("ARADHANA@IDR/Finetune_Dataset/Merged_Dataset_Finetune/weights/best.pt", False, False, True),
        (" (3.01M params, 6.0 MB, nc=1) and Utkarsh's model at ", False),
        ("Utkarsh IDR/Combined_Drone_Dataset/runs/runs/RGB_COMBINED_FINETUNE_V1-3/weights/best.pt", False, False, True),
        (" (3.01M params, 6.0 MB, nc=1). All plotted bounding boxes were standardized to display the label ", False),
        ("UAV", True), (".", False),
    ])

    make_table(
        doc,
        ["Benchmark Metric", "YOLO26s (Aman — Ours)", "Aradhana IDR", "Utkarsh IDR"],
        [
            ["Parameters / Disk Size", "9.95M / 38.5 MB", "3.01M / 6.0 MB", "3.01M / 6.0 MB"],
            ["Model Metadata (nc / names)", "nc=3 (trained on class 0)", "nc=1 ('drone')", "nc=1 ('drone')"],
            ["In-Domain Val mAP@50", "95.94% (Epoch 38)", "80.11% (Epoch 50)", "99.26% (Epoch 20)"],
            ["66 Test Images Detected (Recall)", "41 / 66 (62.1%)", "36 / 66 (54.5%)", "7 / 66 (10.6%)"],
            ["Total Targets Localized (66 imgs)", "51 boxes", "39 boxes", "8 boxes"],
            ["Mean Confidence (66 imgs)", "0.721 (72.1%)", "0.521 (52.1%)", "0.359 (35.9%)"],
            ["9-Aircraft Swarm Formation Test", "9 / 9 detected (0.74–0.77)", "1 / 9 detected (0.27)", "0 / 9 detected"],
            ["droneVideo.mp4 (286 sampled frames)", "226 / 286 (79.0%), conf 0.595", "263 / 286 (92.0%), conf 0.604*", "170 / 286 (59.4%), conf 0.448"],
        ],
        [2.25, 1.55, 1.55, 1.55],
        font_size=7.8,
        align_cols=["left", "center", "center", "center"],
    )
    para(doc, [
        ("*Note on video test: ", True, True),
        ("Aradhana's higher raw frame count on droneVideo.mp4 includes false-positive boxes triggered on the operator's handheld remote controller at T=2.0s, whereas our YOLO26s model locked cleanly onto the drone airframe after takeoff. Utkarsh's model lost tracking completely after ~21s and collapsed to 10.6% recall on the 66 diverse test images despite its 99.26% internal validation mAP — a classic sign of severe overfitting to homogeneous video frames.", False, True),
    ], space_after=4)

    add_figure(doc, FIGS_DIR / "peer_model_comparison_chart.png", 6.4, "Figure 3: Head-to-head generalization benchmark on the 66-image real-world Test Images corpus.")
    para(doc, [
        ("Full 15-page report & raw evaluation data: ", True),
        ("Reports/YOLO26s_UAV_Defense_Evaluation_Report.pdf", False, False, True),
        (" (also kept at root), ", False),
        ("Evaluation_and_Testing/test_eval_results/per_image_results.json", False, False, True),
        (", ", False),
        ("video_evaluation_summary.json", False, False, True),
        (", and ", False),
        ("Scripts/run_full_test_evaluation.py", False, False, True),
        (" / ", False),
        ("Evaluation_and_Testing/run_full_test_evaluation.py", False, False, True),
        (". Note: A quick partial held-out test-set sample (val_batch0–2) is saved in ", False),
        ("Evaluation_and_Testing/runs/val/test_eval_benchmark/", False, False, True),
        ("; the full 17,620-image CPU test evaluation was paused and still needs to be run on a GPU.", False),
    ])

    # =======================================================================
    # 12. COMPLETE HDD FOLDER STRUCTURE & FILE LOCATION MAP
    # =======================================================================
    doc.add_page_break()
    h1(doc, "12. Complete Handover Directory Structure & File Locations (HDD)")
    para(doc, [
        ("Everything needed to continue the project is now organized inside ", False),
        ("/run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/", False, False, True),
        (" (roughly 78 GB free space remaining on the HDD).", False),
    ])

    code_block(
        doc,
        [
            "Aman@idr-DroneDetectionModel/",
            "├── Drone Detection Project Documentation.docx   <-- THIS EXIT HANDOVER DOC (Word)",
            "├── Drone Detection Project Documentation.pdf    <-- THIS EXIT HANDOVER DOC (Twin PDF)",
            "├── project_context.md                           <-- Initial strategy & source links (Aug 25)",
            "├── DAILY_LOG1stSep.md                           <-- Daily log: Anti-UAV RGB & IR extraction",
            "├── DAILY_LOG_Session2.md                        <-- Daily log: Cleaning, Master extraction, audit",
            "├── DAILY_LOG_Session3.md                        <-- Daily log: SSIM keyframe curation",
            "├── kaggle_drone_yolo26s_training.ipynb          <-- Final Kaggle notebook (nc=1/3 safe + live logs)",
            "├── kaggle_drone_yolo26s_training.py             <-- Python script version of Kaggle notebook",
            "├── OneDrive_1_10-16-2026.zip                    <-- Raw Uav2Uav 4K images archive (13.4 GB)",
            "├── OneDrive_1_10-16-2026 (1).zip                <-- Raw Uav2Uav VOC XML annotations (6.3 MB)",
            "├── YOLO26s_UAV_Defense_Evaluation_Report.pdf    <-- 15-page defense benchmark report (Oct 27)",
            "├── YOLO26s_UAV_Model_Report_V1.md               <-- Markdown version of technical report",
            "├── report_figures/                              <-- Original plot/contact-sheet PNGs",
            "├── CuratedDataset/                              <-- FINAL 113,993-pair dataset (UNTOUCHED; see Sec 13)",
            "│   ├── images/{train,val,test}/                 <-- 78,552 / 17,821 / 17,620 images",
            "│   ├── labels/{train,val,test}/                 <-- 78,552 / 17,821 / 17,620 YOLO .txt labels",
            "│   ├── data.yaml                                <-- nc: 1, names: [UAV]",
            "│   ├── curation_report.txt                      <-- Pre-Uav2Uav curation summary (103,992 pairs)",
            "│   ├── resolution_audit_results.json            <-- 6,000-image resolution & bbox audit",
            "│   └── augmentation_audit_report.json           <-- 71,552-image augmentation need audit",
            "├── newDatasets/                                 <-- All 16 raw/cleaned source folders & symlinks",
            "│   ├── Anti-UAV-RGBT-300 -> Utkarsh IDR/...     (symlink)",
            "│   ├── Anti_UAV_1 -> Utkarsh IDR/Anti_UAV_1     (symlink, RGB + IR_dataset)",
            "│   ├── Bird_vs_Drone_dataset -> Utkarsh IDR/... (symlink)",
            "│   ├── UAVDB_clean, UAVfly_* -> Utkarsh IDR/... (symlinks)",
            "│   ├── DataSet1, DataSet2-A, DroneImages-YOLO26, Drones Detection.v6i.yolo26",
            "│   ├── DroneVSbirds-YOLO26, DroneVSbirds2-YOLO26, drone-vs-bird.v1i.yolo26",
            "│   ├── Drone-detection-dataset-master           (650 videos + 203,328 extracted frames)",
            "│   └── Uav2Uav/                                 (Extracted 4K seq 010 & 020: 10,001 pairs)",
            "├── Scripts/                                     <-- All 16 engineering scripts + 8 verifiers",
            "│   └── verification_and_tests/                  (Visual check & dry-run verification scripts)",
            "├── Training_Results/                            <-- [COPIED FROM PC] All weights & CSV logs (824 MB)",
            "│   ├── V1Result_3Class/                         (Run 1: Oct 8–9, 38 ep, mAP@50 89.68%)",
            "│   ├── Reannotation_V1_UAV/                     (Run 2: Oct 10–11, 38 ep, mAP@50 95.94%, BEST)",
            "│   └── Kaggle_Configs/                          (data.yaml, dataset.yaml, dataset-metadata.json)",
            "├── Evaluation_and_Testing/                      <-- [COPIED FROM PC] Test suite & results (41 MB)",
            "│   ├── Test_Images/                             (66 test images + ComplexBG/ + Video/droneVideo.mp4)",
            "│   ├── test_eval_results/                       (per_image_results.json, video summary, annotated/)",
            "│   ├── runs/                                    (val/test_eval_benchmark + web_results/*.mp4)",
            "│   ├── detected_samples/                        (16 Oct 9 Run 1 visual test images)",
            "│   ├── test_detector.py, run_full_test_evaluation.py, generate_peer_comparison_figures.py",
            "│   ├── auto_update_pdf_on_eval_complete.py, test_eval.yaml, uav2uav_blended_verified_grid.jpg",
            "├── Logs/                                        <-- [COPIED FROM PC] Kaggle logs (2.3 MB)",
            "│   └── Kaggle_Training_Logs/                    (download.txt & notebook83e46325e8.log)",
            "└── Reports/                                     <-- Synced report PDF, MD & report_figures/ (90 MB)",
        ],
        title="HDD Directory Map — Aman@idr-DroneDetectionModel/",
    )

    para(doc, [
        ("What was intentionally NOT copied from my PC (", True),
        ("/home/aman-singh-bhadoriya/DroneDetectionDataset/", False, False, True),
        ("): ", True),
        ("images/ and labels/ (20.4 GB — already present in HDD CuratedDataset/ with identical 113,993 counts), Reannotation-resultsV1.zip (380 MB — exact duplicate of extracted Training_Results/Reannotation_V1_UAV/), and __pycache__/.", False),
    ])

    h2(doc, "12.1 Quick Reference of All Scripts Inside Scripts/")
    make_table(
        doc,
        ["Script File", "Purpose"],
        [
            [("extract_ir_frames.py", True), "Extracts 292,915 Anti-UAV thermal IR frames & YOLO labels (resume-safe)."],
            [("fix_bird_vs_drone_dataset.py", True), "Converts Bird_vs_Drone polygons to bboxes; wipes 8,451 bird labels to 0-byte."],
            [("clean_uavdb_dataset.py", True), "Quarantines unmatched UAVDB files; converts 3,572 polygons to bboxes."],
            [("standardize_multiclass_datasets.py", True), "Remaps DataSet1, DroneImages-YOLO26, Drones Detection.v6i to 3 classes."],
            [("fix_new_bird_drone_datasets.py", True), "Fixes class inversion (0:bird↔1:drone) in 3 new bird-vs-drone datasets."],
            [("extract_drone_detection_master.py", True), "Decodes MATLAB .mat files via mcos-decoder; 70/15/15 sequence-level split."],
            [("audit_all_datasets_label_scheme.py", True), "Audits parity, class IDs, polygons, clamping, and YAML across 13 datasets."],
            [("curate_keyframes.py", True), "3-layer SSIM (>=0.92) keyframe curation (753,437 → 103,992 pairs)."],
            [("audit_resolution_and_boxes.py", True), "Audits resolutions & COCO box size percentiles across 6,000 images."],
            [("audit_augmentation_needs.py", True), "Per-image scale, thermal, density & class audit on all 71,552 train images."],
            [("package_for_kaggle.py", True), "Materializes symlinked CuratedDataset to local SSD with retry/resume."],
            [("remap_to_uav_class.py", True), "Collapses all non-empty labels (0,1,2) into single unified class 0 (UAV)."],
            [("blend_uav2uav_dataset.py", True), "Converts 10,001 Uav2Uav VOC XMLs & blends into HDD + PC datasets."],
            [("generate_report_plots.py", True), "Generates training loss, metrics, LR, session & hardware plots."],
            [("generate_peer_comparison_figures.py", True), "Runs 3-model comparison chart & visual grid (labels standardized to UAV)."],
            [("generate_final_report_pdf.py", True), "Latest 15-page ReportLab compiler for YOLO26s_UAV_Defense_Evaluation_Report.pdf."],
        ],
        [2.75, 4.15],
        font_size=7.6,
    )
    para(doc, "All 8 verification helpers live in Scripts/verification_and_tests/: inspect_quarantine_samples.py, test_video_extraction.py, verify_bird_vs_drone_samples.py, verify_extracted_master_samples.py, verify_multiclass_samples.py, verify_new_bird_drone_samples.py, verify_uav_dataset.py, and verify_uavdb_samples.py.")

    # =======================================================================
    # 13. IMPORTANT STORAGE & SYMLINK CAVEAT
    # =======================================================================
    h1(doc, "13. Important Storage Note: Symlinks Inside CuratedDataset/ & newDatasets/")
    para(doc, "As agreed during handover, CuratedDataset/ on this HDD was left untouched so nothing breaks while mounted on this Linux machine. However, the next person must know that not every file inside CuratedDataset/images/ is a physical copy — some are absolute symlinks:")

    make_table(
        doc,
        ["Split", "Total Images", "Regular Files", "Absolute Symlinks", "Uav2Uav Symlinks (included)"],
        [
            ["train", "78,552", "69,917", "8,635", "7,000"],
            ["val", "17,821", "15,958", "1,863", "1,499"],
            ["test", "17,620", "15,888", "1,732", "1,502"],
            ["TOTAL", "113,993", "101,763", "12,230", "10,001"],
        ],
        [1.15, 1.25, 1.35, 1.45, 1.70],
        font_size=8.2,
        align_cols=["left", "right", "right", "right", "right"],
        highlight_last_row=True,
    )
    para(doc, "In the train split, 8,632 symlinks point to /run/media/aman-singh-bhadoriya/Geonix PowerShell S3 - PHDD/Aman@idr-DroneDetectionModel/newDatasets/... (mostly Uav2Uav) and 3 symlinks point into .../Utkarsh IDR/. Similarly, inside newDatasets/, 7 folders (Anti-UAV-RGBT-300, Anti_UAV_1, Bird_vs_Drone_dataset, UAVDB_clean, UAVfly+Bird_vs_drone, UAVfly_Labeled, UAVfly_clean) are absolute symlinks into Utkarsh IDR/.")
    para(doc, [
        ("What to do if you move this HDD to another PC or mount path: ", True),
        ("Either mount the drive under the same path, rewrite symlink prefixes, or materialize everything into real files on an internal SSD using ", False),
        ("python3 Scripts/package_for_kaggle.py --output-dir <your_ssd_path>", False, False, True),
        (" (or ", False), ("cp -rL", False, False, True), (" / ", False), ("tar -chf", False, False, True), (").", False),
    ])

    # =======================================================================
    # 14. CHALLENGES FACED DURING DEVELOPMENT
    # =======================================================================
    h1(doc, "14. Challenges Faced During Development")
    h3(doc, "1. Kaggle ~12-Hour Session Limits and Silent T4×2 Log Hangs")
    para(doc, "Just like in Utkarsh's earlier work, Kaggle's free Tesla T4 sessions stop around 12 hours, cutting both Run 1 (11.39 h) and Run 2 (11.50 h) off at Epoch 38. On October 13, a resumed session also appeared stuck for ~7 hours with zero printed logs on dual T4 GPUs. I fixed this by forcing single GPU (device='cuda:0') and adding a custom live flushed epoch/batch progress logger.")

    h3(doc, "2. External HDD I/O Bottlenecks & Symlink Dependencies")
    para(doc, "Reading over 100,000 image-label pairs from a USB external HDD is painfully slow and keeps the GPU idle waiting for disk reads. My workaround was writing Scripts/package_for_kaggle.py to copy real files onto my laptop's NVMe SSD before uploading or running local tests. For the next phase, sufficient internal SSD storage is strongly recommended.")

    h3(doc, "3. Messy Real-World Annotations & Inverted Labels")
    para(doc, "Every downloaded dataset came in a different format: multi-point polygons instead of bounding boxes (Bird_vs_Drone, UAVDB), bird images mislabeled as drones (Bird_vs_Drone), inverted class IDs where 0=bird and 1=drone (three Roboflow sets), 2,050 real drones missing labels inside UAVDB_clean, 3 missing consecutive frames in Anti_UAV_1 RGB, and MATLAB groundTruth .mat objects inside Halmstad's 650 videos. Each had to be caught, scripted, and visually verified.")

    h3(doc, "4. Massive Video Redundancy & Class Imbalance")
    para(doc, "Out of 753,437 extracted frames, over 85% were near-identical hovering video frames, and drones outnumbered helicopters and airplanes heavily. SSIM keyframe curation cut redundant frames by 86.2% (to 103,992), and collapsing the 3 imbalanced classes into unified UAV boosted mAP@50 from 89.68% to 95.94%.")

    h3(doc, "5. Small-Target Preservation vs. Default Augmentations")
    para(doc, "Because nearly 20% of objects at 640×640 are COCO-small (<32 px), default YOLO mosaic and scaling augmentations would crush distant targets down to unreadable specks. Auditing before training saved us from degrading long-range detection.")

    h3(doc, "6. Checkpoint Head Mismatch Crash (nc=3 vs. nc=1)")
    para(doc, "As documented in Section 8 and Section 9, attempting to strict-resume Run 2's checkpoint (whose YAML left nc=3) inside the updated nc=1 script crashed with a PyTorch shape mismatch. Adding automatic RESUME vs. TRANSFER_LEARNING detection solved it permanently.")

    h3(doc, "7. Sleep / Shutdown Interruptions During Long Scripts")
    para(doc, "My system went to sleep during IR frame extraction (Sep 1) and shut down unexpectedly during Halmstad video extraction (Sep 11). Building every long-running script to be resume-safe saved hours of rework.")

    # =======================================================================
    # 15. CURRENT STATUS
    # =======================================================================
    h1(doc, "15. Current Status (As of Project Exit — December 22, 2026)")
    bullet(doc, "Dataset Pipeline — COMPLETE (Ready for next run): ", "113,993 verified image-label pairs (78,552 train / 17,821 val / 17,620 test) inside CuratedDataset/, including all 10,001 newly blended 4K Uav2Uav air-to-air frames. All sampled labels are unified class 0 (UAV) with 0-byte bird/background negatives.")
    bullet(doc, "Best Trained Model — READY (Trained on 103,992 pre-Uav2Uav pairs): ", "Training_Results/Reannotation_V1_UAV/drone_training/yolo26s_drone/weights/best.pt (YOLO26s, 9.95M params, 38.5 MB, Epoch 38, Val P 95.69%, R 93.94%, mAP@50 95.94%, mAP@50-95 55.62%). Outperforms both peer models on the 66-image real-world test corpus (62.1% recall vs 54.5% and 10.6%).")
    bullet(doc, "Codebase, Tooling & Reports — COMPLETE & SYNCED TO HDD: ", "All training notebooks, preprocessing/curation/audit scripts, Kaggle logs, interactive test_detector.py app, 66-image + video evaluation suite, and 15-page defense PDF report are backed up inside Aman@idr-DroneDetectionModel/.")
    bullet(doc, "GitHub Repository Status (Clean Handover Push): ", "The repository is structured for IDR transfer with code, scripts, notebooks, YAML configs, training metrics CSVs/JSONs, test summary JSONs, README.md, requirements.txt, daily logs, and handover docs pushed to origin/main on https://github.com/amansingh-develops/Drone-Detection-Model.git. Heavy binaries (datasets, .pt checkpoints, raw videos/images, zips, and the 58.8 MB defense report PDF) are excluded via .gitignore and kept safely on this HDD.")

    # =======================================================================
    # 16. WORK REMAINING & RECOMMENDED NEXT STEPS
    # =======================================================================
    h1(doc, "16. Work Remaining and Recommended Next Steps")
    bullet(doc, "1. Train / Fine-Tune on the Full 113,993-Pair Dataset (Including Uav2Uav): ", "Package the updated 113,993-pair CuratedDataset/ to SSD (or upload to Kaggle as a new dataset version) and run training using kaggle_drone_yolo26s_training.py with TRANSFER_LEARNING mode enabled so the detection head switches cleanly from nc=3 to nc=1 (UAV). Cap total epochs at 50–60 (do not waste compute going to 100).")
    bullet(doc, "2. Run Full Held-Out Test Split Evaluation on GPU: ", "Evaluate best.pt across all 17,620 held-out test images (model.val(split='test')) to record official unbiased test mAP, confusion matrix, and F1/PR curves. Also run a separate validation split solely on thermal IR sequences to quantify standalone IR accuracy.")
    bullet(doc, "3. Edge Optimization & Deployment: ", "Export the final best.pt to TensorRT FP16/INT8 for NVIDIA Jetson Orin Nano / AGX Orin and integrate ByteTrack or a lightweight Kalman tracker for continuous frame-to-frame target lock. Add Slicing Aided Hyper Inference (SAHI) for fixed 4K surveillance feeds where distant drones appear smaller than 16 px.")
    bullet(doc, "4. Reduce False Positives on Ground Clutter & Avian Edge Cases: ", "Collect more adverse weather (fog/rain) and heavy-canopy dive frames, plus continue using kinematic velocity gating in the tracker to reject non-drone jumps or specular sun glare.")
    bullet(doc, "5. Event Camera Pipeline & Multi-Modal Fusion (Future Scope): ", "As noted in Utkarsh's handover, the Event camera data inside Utkarsh IDR/FRED/ has still not been processed. Long-term goal remains RGB + Thermal IR + Event camera fusion for night, rain, occlusion, and high-speed counter-UAV interception.")
    bullet(doc, "6. Hardware Recommendation: ", "Provide an internal NVMe SSD (at least 500 GB–1 TB free) and a local GPU with 16–24 GB+ VRAM so future training runs do not rely on USB HDD reads or Kaggle's 12-hour session cap.")

    # =======================================================================
    # 17. ANNOTATION CONVERSION FORMULAS & QUICK COMMANDS
    # =======================================================================
    h1(doc, "17. Annotation Conversion Reference & Useful Commands")
    para(doc, "All training labels in CuratedDataset/labels/ follow standard normalized YOLO format: class_id x_center y_center width height (values in [0, 1]). Pure negative frames (birds, empty sky) are empty 0-byte .txt files.")
    code_block(
        doc,
        [
            "1) Pascal VOC XML (Uav2Uav) / Corner Box [xmin, ymin, xmax, ymax]  -->  YOLO format:",
            "     bw = xmax - xmin,   bh = ymax - ymin",
            "     xc = (xmin + bw / 2) / img_w,    yc = (ymin + bh / 2) / img_h",
            "     w  = bw / img_w,                 h  = bh / img_h",
            "     Output line:  0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}",
            "",
            "2) Polygon Segmentation [x1 y1 x2 y2 ... xN yN] (Bird_vs_Drone, UAVDB)  -->  YOLO format:",
            "     xmin = min(xs), xmax = max(xs), ymin = min(ys), ymax = max(ys)",
            "     Apply same xc, yc, w, h formulas (already normalized if input coords are in [0, 1]).",
            "",
            "3) Common commands (run from Aman@idr-DroneDetectionModel/):",
            "     # Materialize symlinked CuratedDataset to a fast local SSD:",
            "     python3 Scripts/package_for_kaggle.py --output-dir /path/to/ssd/DroneDetectionDataset",
            "     # Run interactive webcam / IP cam / file test UI:",
            "     python3 Evaluation_and_Testing/test_detector.py",
            "     # Re-run full 66-image + droneVideo.mp4 peer benchmark (UAV labels):",
            "     python3 Evaluation_and_Testing/run_full_test_evaluation.py",
            "     # Regenerate 15-page defense PDF report:",
            "     python3 Scripts/generate_final_report_pdf.py",
        ],
        title="Conversion Formulas & Handover Commands",
    )

    h2(doc, "17.1 External Links & Peer Reference Paths")
    bullet(doc, "GitHub Repo: ", "https://github.com/amansingh-develops/Drone-Detection-Model.git")
    bullet(doc, "Kaggle Dataset (Run 1, 3-class, 103,992 pairs): ", "amansinghbhadoriyads/drone-detection-curated-dataset")
    bullet(doc, "Kaggle Dataset (Run 2, unified UAV labels, 103,992 pairs): ", "amansinghbhadoriyads/updatedannotation-dataset")
    bullet(doc, "Upstream Public Sources (see project_context.md): ", "Halmstad Drone-detection-dataset (github.com/DroneDetectionThesis/Drone-detection-dataset), Roboflow bird-and-drone (antiuav-9-aniket) & drone-vs-bird (dam-tpuul), Kaggle Bird vs Drone (stealthknight/bird-vs-drone), Distant Bird Detection (github.com/kakitamedia/drone_dataset), WOSDETC Challenge (github.com/wosdetc/challenge).")
    bullet(doc, "Peer Benchmark Checkpoints (on same HDD): ", "ARADHANA@IDR/Finetune_Dataset/Merged_Dataset_Finetune/weights/best.pt  |  Utkarsh IDR/Combined_Drone_Dataset/runs/runs/RGB_COMBINED_FINETUNE_V1-3/weights/best.pt")

    para(doc, "— End of Document | Prepared personally by Aman Singh Bhadoriya for IDR Project Exit Handover (December 22, 2026).", space_after=0)

    # Save DOCX
    doc.save(str(OUT_DOCX))
    print(f"[OK] Saved DOCX: {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")

    # Convert DOCX -> PDF using LibreOffice (exact twin)
    cmd = [
        "soffice", "--headless", "--convert-to", "pdf",
        "--outdir", str(HDD_ROOT),
        str(OUT_DOCX),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"LibreOffice PDF conversion failed: {res.stderr}")
    out_pdf = HDD_ROOT / "Drone Detection Project Documentation.pdf"
    print(f"[OK] Saved PDF:  {out_pdf} ({out_pdf.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_document()
