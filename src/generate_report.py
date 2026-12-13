from pathlib import Path
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


def build_report(out_pdf: Path) -> None:
    out_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=13 * mm,
        bottomMargin=12 * mm,
        title="Retinal OCT Disease Classification (CV-035)",
        author="Hussein Dhia Ali Khalloof Al-Taie",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=2,
    )
    meta_style = ParagraphStyle(
        "ReportMeta",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=12.5,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#334155"),
        spaceAfter=1.5,
    )
    h_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=14,
        textColor=colors.HexColor("#1e3a8a"),
        spaceBefore=6,
        spaceAfter=3,
    )
    body_style = ParagraphStyle(
        "Body11",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=14.2,
        alignment=TA_JUSTIFY,
        textColor=colors.HexColor("#111827"),
        spaceAfter=3,
    )
    step_style = ParagraphStyle(
        "Step11",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.8,
        leading=13.8,
        alignment=TA_LEFT,
        leftIndent=10,
        firstLineIndent=-10,
        textColor=colors.HexColor("#111827"),
        spaceAfter=2.5,
    )
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9,
        leading=11.5,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#475569"),
        spaceBefore=2,
        spaceAfter=4,
    )
    footer_style = ParagraphStyle(
        "FooterNote",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=9.5,
        leading=12,
        alignment=TA_LEFT,
        textColor=colors.HexColor("#475569"),
        spaceBefore=5,
    )

    story = []

    # 3-line Header
    story.append(Paragraph("Retinal OCT Disease Classification", title_style))
    story.append(
        Paragraph(
            "<b>Student:</b> Hussein Dhia Ali Khalloof Al-Taie (Morning Study) | <b>Course:</b> COM404 Computer Vision",
            meta_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Project Code:</b> CV-035 | <b>GitHub:</b> https://github.com/haider12had-ctrl/COM404-CV035-Hussein-Dhia",
            meta_style,
        )
    )
    story.append(Spacer(1, 3))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1")))

    # 1. Problem
    story.append(Paragraph("1. Problem", h_style))
    story.append(
        Paragraph(
            "Automated classification of retinal Optical Coherence Tomography (OCT) scans into four clinical categories "
            "(<b>CNV</b>: choroidal neovascularization, <b>DME</b>: diabetic macular edema, <b>Drusen</b>, and <b>Normal</b>) "
            "supports ophthalmologists in early macular disease screening. Models are evaluated using Test Accuracy and "
            "threshold-free One-vs-Rest (OVR) macro-AUC across all four classes.",
            body_style,
        )
    )

    # 2. Data
    story.append(Paragraph("2. Data", h_style))
    story.append(
        Paragraph(
            "We use <b>OCTMNIST</b> from MedMNIST v2 (https://medmnist.com/), comprising 109,309 grayscale 28×28 retinal "
            "scans using the official split: 97,477 training (CNV: 33,484; DME: 10,213; Drusen: 7,754; Normal: 46,026), "
            "10,832 validation, and 1,000 balanced test images (250 per class). Pixel intensities were standardized to "
            "[-1, 1] (mean = 0.5, std = 0.5), with random horizontal flips (p = 0.5), ±10° rotations, and 6% affine "
            "translations applied solely in the augmentation experiment.",
            body_style,
        )
    )

    # 3. Method
    story.append(Paragraph("3. Method", h_style))
    steps = [
        "<b>1. Deterministic Data Pipeline:</b> Load official train/val/test splits into memory with fixed random seed 42 across Python, NumPy, PyTorch, and DataLoader shuffling.",
        "<b>2. Baseline CNN from Scratch (Lecture L10):</b> Train a custom 3-block 28×28 CNN (101,412 trainable parameters) using Conv2d–BatchNorm–ReLU–MaxPool blocks (32→64→128 channels), AdaptiveAvgPool2d(1), and a dropout linear head.",
        "<b>3. Pretrained ResNet-18 Fine-Tuning (Lecture L13):</b> Fine-tune ImageNet-pretrained ResNet-18 (11,178,564 parameters) adapted via 1-to-3 grayscale channel replication and a 4-class dropout classification head.",
        "<b>4. Class-Imbalance Handling:</b> Apply square-root inverse-frequency class weights in CrossEntropyLoss to counter the 6:1 Normal-vs-Drusen training skew.",
        "<b>5. Optimization & Checkpointing:</b> Train with AdamW (lr = 1e-3 with CosineAnnealingLR for 8 epochs on BaselineCNN; max_lr = 5e-4 with OneCycleLR for 5 epochs on ResNet-18; batch_size = 256), saving checkpoints with highest validation macro-AUC.",
        "<b>6. Threshold-Free Evaluation:</b> Evaluate all best checkpoints on the unseen 1,000-image test set using OVR macro-AUC, per-class ROC curves, macro-F1, confusion matrix, and high-confidence failure-case inspection.",
    ]
    for s in steps:
        story.append(Paragraph(s, step_style))

    # 4. Results
    story.append(Paragraph("4. Results", h_style))

    table_data = [
        ["Experiment", "Params", "Aug", "Val Acc", "Val AUC", "Test Acc", "Test Macro-AUC", "Macro-F1"],
        ["BaselineCNN (Scratch)", "101,412", "No", "0.8952", "0.9682", "0.7840", "0.9574", "0.7761"],
        ["PretrainedResNet18 (No Aug)", "11,178,564", "No", "0.9101", "0.9742", "0.7470", "0.9441", "0.7253"],
        ["PretrainedResNet18 + Aug", "11,178,564", "Yes", "0.8769", "0.9609", "0.7590", "0.9513", "0.7319"],
    ]
    col_widths = [47 * mm, 21 * mm, 12 * mm, 16 * mm, 16 * mm, 17 * mm, 28 * mm, 19 * mm]
    tbl = Table(table_data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.8),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#eff6ff")),
                ("FONTNAME", (5, 1), (7, 1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 5))

    roc_img_path = ROOT_DIR / "results" / "roc_curves.png"
    roc_img = Image(str(roc_img_path), width=174 * mm, height=70 * mm, kind="proportional")
    roc_img.hAlign = "CENTER"
    story.append(roc_img)
    story.append(
        Paragraph(
            "Figure 1: Left — Per-class and OVR macro-average ROC curves for the best model (BaselineCNN, Macro-AUC = 0.9574). "
            "Right — Macro-average ROC comparison across all three experiments.",
            caption_style,
        )
    )

    # 5. Analysis
    story.append(Paragraph("5. Analysis", h_style))
    story.append(
        Paragraph(
            "<b>BaselineCNN</b> achieved higher test accuracy (<b>78.40%</b>) and macro-AUC (<b>0.9574</b>) than fine-tuned "
            "<b>PretrainedResNet18</b> (<b>74.70%</b>, AUC <b>0.9441</b>), despite ResNet-18 attaining higher validation accuracy "
            "(<b>91.01%</b> vs. <b>89.52%</b>). Because the validation split mirrors the imbalanced training distribution "
            "(47.2% Normal, 8.0% Drusen) whereas the test split is uniform (25% per class), the 11.18M-parameter ResNet-18 "
            "overfit majority classes and lost discriminative spatial detail through its stride-2 7×7 stem on 28×28 inputs. "
            "Adding OCT-safe <b>Data Augmentation</b> mitigated overfitting and raised ResNet-18 test accuracy from <b>74.70%</b> to "
            "<b>75.90%</b> (+1.20%) and macro-AUC to <b>0.9513</b>. On the best model, per-class test AUC reached <b>0.9735</b> (CNV), "
            "<b>0.9673</b> (Normal), <b>0.9658</b> (DME), and <b>0.9232</b> (Drusen). Error inspection in "
            "<i>results/failure_cases.png</i> confirms that high-confidence misclassifications (#555 Drusen→CNV at 100.0%, "
            "#882 DME→CNV at 99.3%, #243 CNV→DME at 99.2%) occur when scan-border padding artifacts or focal RPE elevations "
            "mimic neovascular lesions.",
            body_style,
        )
    )

    # 6. Limits & Next Step
    story.append(Paragraph("6. Limits &amp; Next Step", h_style))
    story.append(
        Paragraph(
            "<b>Limitation:</b> Low 28×28 spatial resolution blurs fine localized Drusen deposits and amplifies border-alignment "
            "artifacts, causing frequent confusion between Drusen and CNV. "
            "<b>Next Step:</b> Fine-tune on higher-resolution 224×224 OCT images using focal loss or class-balanced batch sampling.",
            body_style,
        )
    )

    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#cbd5e1")))
    story.append(
        Paragraph(
            "Acknowledgment: AI coding assistance (Gemini / Antigravity) was used to help structure scripts and formatting; "
            "all code, model training runs, evaluation metrics, and report figures were independently executed and verified by the student.",
            footer_style,
        )
    )

    doc.build(story)


if __name__ == "__main__":
    pdf_path = ROOT_DIR / "report" / "report.pdf"
    build_report(pdf_path)
    reader = PdfReader(str(pdf_path))
    print(f"Generated {pdf_path} | Pages: {len(reader.pages)} | Size: {pdf_path.stat().st_size:,} bytes")
