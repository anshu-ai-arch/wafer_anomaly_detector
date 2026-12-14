from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

OUT = "reports/Wafer Anomaly Detector Project Report.docx"

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)

def cell_text(cell, text, bold=False, color=None, size=8):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(str(text))
    r.bold = bold
    r.font.name = "Aptos"
    r.font.size = Pt(size)
    if color: r.font.color.rgb = RGBColor(*color)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER

def table(doc, headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Table Grid"
    for i, h in enumerate(headers):
        cell_text(t.rows[0].cells[i], h, True, (255,255,255), 8)
        shade(t.rows[0].cells[i], "1F4E79")
    for n, row in enumerate(rows):
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cell_text(cells[i], value)
            if n % 2: shade(cells[i], "EAF2F8")
    doc.add_paragraph().paragraph_format.space_after = Pt(0)

def bullet(doc, lead, text):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(lead); r.bold = True
    p.add_run(text)

doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(.55); sec.bottom_margin = Inches(.55)
sec.left_margin = Inches(.62); sec.right_margin = Inches(.62)
styles = doc.styles
styles["Normal"].font.name = "Aptos"; styles["Normal"].font.size = Pt(9)
styles["Normal"].paragraph_format.space_after = Pt(3)
styles["Normal"].paragraph_format.line_spacing = 1.02
for name, size, color in (("Title",19,"1F4E79"),("Heading 1",12.5,"1F4E79"),("Heading 2",10.5,"2F5597")):
    styles[name].font.name = "Aptos Display"; styles[name].font.size = Pt(size)
    styles[name].font.bold = True; styles[name].font.color.rgb = RGBColor.from_string(color)
    styles[name].paragraph_format.space_before = Pt(5); styles[name].paragraph_format.space_after = Pt(2)

p = doc.add_paragraph(style="Title"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("Wafer Anomaly Detector")
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Project report: architecture, signal-processing enhancement, and WM-811K results")
r.italic = True; r.font.size = Pt(9); r.font.color.rgb = RGBColor(89,89,89)

doc.add_heading("Executive summary", 1)
p = doc.add_paragraph()
p.add_run("We built a review-first semiconductor defect analysis system. ").bold = True
p.add_run("It combines written defect definitions, wafer geometry, signal-processing features, confidence gates, trusted measurements, and human approval into a traceable case file. On the fixed 1,614-map WM-811K test split, the strongest evaluated model is geometry plus ridge processing at 90.27% nine-class label accuracy, improving on the geometry baseline at 90.09%.")

doc.add_heading("What we built", 1)
bullet(doc, "Definition-aware classification. ", "Defect Cards describe each class, criteria, and look-alikes so the labeler has an explicit reference.")
bullet(doc, "Wafer geometry head. ", "The system measures failure density by radius and wafer edge distance, sectors, connected components, cluster offset, shape, and local density.")
bullet(doc, "Signal-processing enhancement. ", "A directional Gaussian ridge filter searches for elongated scratch-like responses on the native die grid. A strip contrast check tests whether the response has line structure instead of isolated noise.")
bullet(doc, "Orchestrator and review gates. ", "Confidence, class-specific thresholds, score margins, numeric evidence, novelty, and failed checks can route a case to human review.")
bullet(doc, "Evidence and governance. ", "Approved wafer maps and reviewed SEM masks can support numeric rules. Unverified SEM geometry stays in review. Case logs and correction approvals preserve the original decision.")

doc.add_heading("How the signal-processing layer works", 1)
p = doc.add_paragraph()
p.add_run("The ridge filter is the main technical improvement. ").bold = True
p.add_run("Scratch defects are thin, elongated structures, while many wafer classes form compact clusters or rings. The filter applies directional Gaussian responses across several orientations, retains the strongest line-like response, and measures its elongation, angular concentration, contrast, and strip continuity. These measurements are appended to the existing geometry features; they do not replace the original evidence. This lets the classifier distinguish a true scratch pattern from a compact failure blob and gives the review layer interpretable signals to log.")

doc.add_heading("Evaluation design", 1)
doc.add_paragraph("WM-811K was split by lot into reference, calibration, and held-out test groups. Model selection and thresholds used reference and calibration lots; the 1,614-map test split was scored once at the end. CPU-only Kaggle runs were used for wafer experiments, preserving GPU quota. The strict policy reports both candidate label accuracy and the accuracy of cases that the system auto-accepted.")
table(doc, ["Model / policy", "Label accuracy", "Auto-accept accuracy", "Review coverage"], [
    ["Geometry baseline, strict policy", "90.09% (1,454/1,614)", "96.03% (1,138/1,185)", "26.58% (429)"],
    ["Geometry + ridge, strict policy", "90.27% (1,457/1,614)", "95.31% (896/938)", "41.88% (676)"],
    ["Pairwise Loc review add-on", "90.09% label unchanged", "96.46% (1,118/1,159)", "28.19% (455)"],
])

doc.add_page_break()
doc.add_heading("Results by defect class", 1)
doc.add_paragraph("The ridge candidate improves the overall held-out result and Scratch sensitivity. Loc remains the hardest class because its compact off-center cluster overlaps visually with Edge-Loc, Center, Donut, and Scratch patterns.")
table(doc, ["Class", "Correct / total", "Recall"], [
    ["Center","194 / 200","97.0%"],["Donut","158 / 167","94.61%"],["Edge-Loc","180 / 200","90.0%"],
    ["Edge-Ring","192 / 200","96.0%"],["Loc","141 / 200","70.5%"],["Near-full","47 / 47","100%"],
    ["Random","184 / 200","92.0%"],["Scratch","172 / 200","86.0%"],["none","189 / 200","94.5%"],
    ["Overall","1,457 / 1,614","90.27%"],
])

doc.add_heading("Signal-processing result", 1)
p = doc.add_paragraph()
p.add_run("Geometry plus ridge detected 194/200 Scratch maps, compared with 190/200 for geometry alone. ").bold = True
p.add_run("Scratch average precision rose from 91.33% to 94.81%. At a matched retrospective false-positive budget, ridge retained 194 Scratch detections versus 190 for geometry. Feature extraction plus batched inference averaged about 11.42 ms per wafer in the CPU run. Hysteresis was also tested as a connected weak-to-strong ridge extension; it reduced some false alarms but lowered nine-class accuracy, so it remains experimental and disabled by default.")

doc.add_heading("Review safety and human control", 1)
bullet(doc, "Confidence is explicit. ", "Every candidate carries scores, confidence, threshold, and score-margin evidence.")
bullet(doc, "Unverified SEM is contained. ", "The orchestrator marks estimated SEM geometry unreliable for numeric rules and routes it to review.")
bullet(doc, "Corrections are controlled. ", "A reviewer proposes a correction, an independent approver accepts or rejects it, and the original case remains immutable.")
bullet(doc, "Loc rescue is conservative. ", "The pairwise verifier sends doubtful accepted cases to review rather than changing labels automatically. In the historical evaluation it caught 6 wrong Loc accepts, increasing accepted accuracy from 96.03% to 96.46%.")

doc.add_heading("Conclusion and next step", 1)
p = doc.add_paragraph()
p.add_run("The project now has a complete core logic and a reproducible evaluation path. ").bold = True
p.add_run("Geometry plus ridge is the best model candidate because it gives the highest held-out label accuracy and the strongest Scratch signal. The existing geometry policy remains the safer operational default until ridge-specific class thresholds are calibrated on fresh unseen lots. The next engineering step is to package the frozen ridge checkpoint and calibrated policy into the standard CLI, then verify the same review and accuracy targets on new lots before production adoption.")

foot = doc.sections[0].footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
foot.add_run("Wafer Anomaly Detector  |  Project report  |  14 December 2026").font.size = Pt(8)
doc.save(OUT)
print(OUT)

