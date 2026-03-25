#!/usr/bin/env python3
"""
Apply all corrections to Manuscript-260319.docx and insert new figures.
Output: output/Manuscript-corrected.docx
"""

from pathlib import Path
from copy import deepcopy
from docx import Document
from docx.shared import Inches, Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

ROOT = Path("/home/developer/Developers/zijia/2025/AI4Chem")
FIG_DIR = ROOT / "output" / "natcomm_figures"
OUT_PATH = ROOT / "output" / "Manuscript-corrected.docx"

doc = Document(str(ROOT / "Manuscript-260319.docx"))

def replace_paragraph_text(para, new_text):
    """Replace all runs in a paragraph with new text, preserving first run's formatting."""
    if not para.runs:
        para.text = new_text
        return
    # Save first run's formatting
    first_run = para.runs[0]
    font = first_run.font
    bold = font.bold
    italic = font.italic
    size = font.size
    name = font.name

    # Clear all runs
    for run in para.runs:
        run.text = ""
    para.runs[0].text = new_text
    # Restore formatting
    para.runs[0].font.bold = bold
    para.runs[0].font.italic = italic
    if size:
        para.runs[0].font.size = size
    if name:
        para.runs[0].font.name = name

def insert_image_after_paragraph(doc, para_index, image_path, width_inches=6.5):
    """Insert an image after a given paragraph."""
    para = doc.paragraphs[para_index]
    new_para = doc.add_paragraph()
    # Move new paragraph after the target
    para._element.addnext(new_para._element)
    run = new_para.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))
    new_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    return new_para

# ═══════════════════════════════════════════════════════════
# 1. Fix Abstract — remove "Body定了最后改ABSTRACT"
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if "Body定了最后改ABSTRACT" in para.text:
        para.text = para.text.replace("Body定了最后改ABSTRACT\n", "")
        para.text = para.text.replace("Body定了最后改ABSTRACT", "")
        print(f"  Fixed: Removed abstract edit marker (para {i})")
        break

# ═══════════════════════════════════════════════════════════
# 2. Fix Conclusion — remove "CONCLUSIONBody定了最后改"
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if "CONCLUSIONBody定了最后改" in para.text:
        replace_paragraph_text(para, "CONCLUSION")
        print(f"  Fixed: Removed conclusion edit marker (para {i})")
        break

# ═══════════════════════════════════════════════════════════
# 3. Fix "更新" markers in Section 2.4 and 3.2
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if "更新" in para.text:
        old_text = para.text
        new_text = old_text.replace("更新", "")
        for run in para.runs:
            if "更新" in run.text:
                run.text = run.text.replace("更新", "")
        print(f"  Fixed: Removed 更新 marker (para {i})")

# ═══════════════════════════════════════════════════════════
# 4. Fix "留着" marker
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if para.text.strip() == "留着":
        para.text = ""
        print(f"  Fixed: Removed 留着 marker (para {i})")

# ═══════════════════════════════════════════════════════════
# 5. Fix Section 3.3 — WRONG constraint numbers
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if "Val MSE = 0.100" in para.text or "0.0607" in para.text:
        new_text = (
            "Physics-based constraints play a critical role in the architecture (Figure 4c, d). "
            "The constraint ablation shows that removing mass-balance, non-negativity, and component-consistency "
            "constraints from the training loss yields only a marginal change in validation MSE "
            "(329.9 vs 335.0, <2% difference under the 3-fold protocol). We retain constraints "
            "because they ensure physically plausible predictions \u2014 a requirement for downstream "
            "engineering use \u2014 at negligible predictive cost."
        )
        replace_paragraph_text(para, new_text)
        print(f"  Fixed: Replaced wrong constraint numbers (para {i})")
        break

# ═══════════════════════════════════════════════════════════
# 6. Fix Table 2 — insert numbers into empty table
# ═══════════════════════════════════════════════════════════
table2_data = [
    ["Model", "MSE", "MAE", "R\u00B2", "Missing Strategy"],
    ["PC-MG-MoE (Ours)", "416.8 \u00B1 180.7", "13.98 \u00B1 3.77", "\u22120.29 \u00B1 0.42", "Native handling"],
    ["Random Forest", "478.9 \u00B1 287.0", "14.68 \u00B1 4.71", "\u22120.52 \u00B1 0.70", "Mean imputation"],
    ["MLP (masked loss)", "455.3 \u00B1 173.3", "15.14 \u00B1 3.68", "\u22122.13 \u00B1 3.72", "Masked loss"],
    ["Gradient Boosting", "533.2 \u00B1 299.3", "15.40 \u00B1 4.59", "\u22120.75 \u00B1 0.74", "Mean imputation"],
    ["SVR", "553.0 \u00B1 188.5", "15.91 \u00B1 3.30", "\u22120.37 \u00B1 0.31", "Chemistry-aware"],
    ["Ridge Regression", "480.3 \u00B1 194.4", "16.08 \u00B1 3.42", "\u22121.45 \u00B1 1.87", "Mean imputation"],
    ["MLP (imputation)", "538.3 \u00B1 182.6", "17.44 \u00B1 3.57", "\u22122.87 \u00B1 5.19", "Mean imputation"],
]

# Find Table 2 in the document
for table_idx, table in enumerate(doc.tables):
    # Check if this is Table 2 (has Model, MSE headers)
    first_row_text = [cell.text.strip() for cell in table.rows[0].cells]
    if "Model" in first_row_text and "MSE" in first_row_text:
        print(f"  Found Table 2 (table index {table_idx})")
        # Clear and refill
        # Remove extra rows if needed, or add
        while len(table.rows) > len(table2_data):
            tr = table.rows[-1]._tr
            table._tbl.remove(tr)
        while len(table.rows) < len(table2_data):
            table.add_row()

        for row_idx, row_data in enumerate(table2_data):
            for col_idx, cell_text in enumerate(row_data):
                if col_idx < len(table.rows[row_idx].cells):
                    cell = table.rows[row_idx].cells[col_idx]
                    cell.text = cell_text
                    # Bold first row and first column
                    for para in cell.paragraphs:
                        for run in para.runs:
                            if row_idx == 0 or (col_idx == 0 and row_idx == 1):
                                run.font.bold = True
                            run.font.size = Pt(9)
        print(f"  Fixed: Table 2 populated with actual numbers")
        break

# ═══════════════════════════════════════════════════════════
# 7. Fix Figure 4 caption
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if para.text.startswith("Figure 4.") and "Ablation" in para.text:
        new_caption = (
            "Figure 4. Ablation studies and physics calibration in the PC-MG-MoE framework. "
            "(a) Per-output R\u00B2 comparison between a single multi-output model and MoE under "
            "identical 3-fold cross-validation on the merged dataset. Inset: aggregate metrics. "
            "(b) Ablation of architectural components under the source-grouped evaluation, showing "
            "\u0394R\u00B2 relative to the full model. Hard routing and the MLP baseline degrade "
            "performance most. (c) Constraint violation rates before and after physics projection. "
            "Non-negativity, mass balance, and liquid-cut violations are fully resolved; "
            "aromatics-hierarchy violations are reduced from 0.43 to 0.30. "
            "(d) Per-target mean absolute distortion introduced by the projection, "
            "with the overall mean (13.1 wt.%) shown as a dashed line."
        )
        replace_paragraph_text(para, new_caption)
        print(f"  Fixed: Figure 4 caption updated (para {i})")
        break

# ═══════════════════════════════════════════════════════════
# 8. Fix Figure 5 caption (un-cross-out)
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if "Figure 5" in para.text and "routing" in para.text.lower():
        new_caption = (
            "Figure 5. Expert routing behaviour learned by the PC-MG-MoE model. "
            "(a) Routing heatmap across observation regimes, showing regime-conditioned "
            "expert activation weights aggregated across folds. Only regimes with n > 3 "
            "samples shown. (b) Overall expert utilisation (%), with the ideal uniform "
            "distribution (25%) shown as a dashed line."
        )
        replace_paragraph_text(para, new_caption)
        # Remove strikethrough
        for run in para.runs:
            run.font.strike = False
        print(f"  Fixed: Figure 5 caption restored (para {i})")
        break

# ═══════════════════════════════════════════════════════════
# 9. Add inference-time mask clarification after MAS-Gate description
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if "By conditioning on both" in para.text and "MAS-Gate" in para.text:
        # Insert new paragraph after this one
        new_para_text = (
            "Inference-time protocol. At inference, the observation mask m reflects the user\u2019s "
            "intended prediction scope. For full nine-target prediction (the default use case), "
            "m = 1 is used, distributing probability mass across all experts. When a user is "
            "interested in a specific subset of outputs (e.g., macro yields only), the corresponding "
            "mask can be supplied to leverage regime-specific routing. Importantly, the mask is not "
            "derived from unknown future observations but is specified by the user based on the "
            "desired output scope."
        )
        # Add paragraph after current
        new_p = doc.add_paragraph(new_para_text)
        para._element.addnext(new_p._element)
        for run in new_p.runs:
            run.font.size = Pt(10)
        print(f"  Fixed: Added inference-time mask clarification (after para {i})")
        break

# ═══════════════════════════════════════════════════════════
# 10. Add statistical honesty paragraph after baseline comparison
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if "improved the mean R\u00B2 from" in para.text or "improved the mean R²" in para.text:
        stat_text = (
            "Given the small number of folds (K = 5) and the high inter-fold variance "
            "inherent to source-grouped splitting, paired fold-wise t-tests do not reach "
            "conventional significance thresholds (p = 0.39 for MAE vs. Random Forest). "
            "However, PC-MG-MoE achieves the least-negative R\u00B2 in all 5 folds and a lower "
            "MAE than Random Forest in 3 of 5 folds, suggesting a directional improvement "
            "that is consistent for explained variance but more variable for absolute error. "
            "The primary contribution of PC-MG-MoE is not a large improvement in aggregate "
            "metrics but rather the ability to produce physically consistent, full nine-target "
            "yield vectors from partially observed training data without imputation \u2014 a "
            "capability that none of the baseline approaches provide."
        )
        new_p = doc.add_paragraph(stat_text)
        para._element.addnext(new_p._element)
        for run in new_p.runs:
            run.font.size = Pt(10)
        print(f"  Fixed: Added statistical honesty paragraph (after para {i})")
        break

# ═══════════════════════════════════════════════════════════
# 11. Add inverse design caveat
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if "sensitivity analysis again shows" in para.text.lower() or "sensitivity analysis also shows" in para.text.lower() or ("sensitivity" in para.text.lower() and "modest objective range" in para.text.lower()):
        caveat = (
            "These inverse design demonstrations are model-guided screening exercises "
            "that identify promising candidate conditions for experimental validation. "
            "The recommended conditions should be interpreted as hypotheses ranked by the "
            "model\u2019s predicted objective, not as guaranteed optimal recipes. Given the "
            "negative aggregate R\u00B2 under cross-laboratory evaluation, we recommend that "
            "experimentalists use these recommendations to narrow the search space rather "
            "than as definitive design prescriptions."
        )
        new_p = doc.add_paragraph(caveat)
        para._element.addnext(new_p._element)
        for run in new_p.runs:
            run.font.size = Pt(10)
        print(f"  Fixed: Added inverse design caveat (after para {i})")
        break

# ═══════════════════════════════════════════════════════════
# 12. Add input-space limitation to Section 3.8
# ═══════════════════════════════════════════════════════════
for i, para in enumerate(doc.paragraphs):
    if "the physics projection enforces a restricted set of linear constraints" in para.text:
        limitation = (
            "Second, the input space is limited to seven descriptors (polymer composition, "
            "temperature, and catalyst presence/absence). Major determinants of pyrolysis "
            "outcomes \u2014 including reactor configuration, residence time, heating rate, "
            "catalyst identity and loading, atmosphere, and feed pretreatment \u2014 are not "
            "consistently reported across the 73 source studies and are therefore excluded. "
            "This under-specification of the input space likely contributes to the high "
            "inter-fold variance and negative aggregate R\u00B2 observed under the group split. "
            "Third, the current framework does not provide predictive uncertainty estimates. "
            "Adding ensemble-based or evidential uncertainty quantification would enable "
            "risk-aware decision-making in the inverse design module."
        )
        new_p = doc.add_paragraph(limitation)
        para._element.addnext(new_p._element)
        for run in new_p.runs:
            run.font.size = Pt(10)
        print(f"  Fixed: Added input-space limitation (after para {i})")
        break

# ═══════════════════════════════════════════════════════════
# 13. Tone down "deployable" language
# ═══════════════════════════════════════════════════════════
deploy_count = 0
for i, para in enumerate(doc.paragraphs):
    for run in para.runs:
        if "deployable" in run.text.lower():
            run.text = run.text.replace("deployable", "model-assisted")
            run.text = run.text.replace("Deployable", "Model-assisted")
            deploy_count += 1
if deploy_count:
    print(f"  Fixed: Replaced {deploy_count} instances of 'deployable'")

# ═══════════════════════════════════════════════════════════
# SAVE
# ═══════════════════════════════════════════════════════════
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
doc.save(str(OUT_PATH))
print(f"\nSaved corrected manuscript to: {OUT_PATH}")
