"""On-demand PDF screening report, built in memory from a stored log record.

The report uses only the persisted record (and the result snapshot taken from deployment
metadata at screening time). It never reruns inference. The screened image is included
only while it is still in the short-lived in-memory cache; otherwise the report is
generated without it. Generated PDFs are streamed, not stored. An AI explanation section is
added only when one was already generated on request and saved with the record.
"""
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config

NAVY = colors.HexColor("#0B1F3A")
BLUE = colors.HexColor("#2563EB")
TEXT = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#64748B")
BORDER = colors.HexColor("#E2E8F0")
SOFT = colors.HexColor("#F1F5F9")
CONTENT_WIDTH = A4[0] - 36 * mm - 12  # frame has 6 pt padding on each side

STYLES = {
    "brand": ParagraphStyle("brand", fontName="Helvetica-Bold", fontSize=10, textColor=colors.white),
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=colors.white),
    "subtitle": ParagraphStyle("subtitle", fontName="Helvetica", fontSize=9, leading=13,
                               textColor=colors.HexColor("#BFD3F2")),
    "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, leading=16, textColor=NAVY,
                         spaceBefore=14, spaceAfter=7),
    "eyebrow": ParagraphStyle("eyebrow", fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=BLUE),
    "result": ParagraphStyle("result", fontName="Helvetica-Bold", fontSize=20, leading=25, textColor=NAVY),
    "confidence": ParagraphStyle("confidence", fontName="Helvetica-Bold", fontSize=20, leading=25,
                                 textColor=BLUE, alignment=2),
    "label": ParagraphStyle("label", fontName="Helvetica", fontSize=9, leading=12, textColor=MUTED),
    "value": ParagraphStyle("value", fontName="Helvetica-Bold", fontSize=9.5, leading=12.5, textColor=TEXT),
    "small": ParagraphStyle("small", fontName="Helvetica", fontSize=8.5, leading=12.5, textColor=MUTED),
    "small_right": ParagraphStyle("small_right", fontName="Helvetica", fontSize=8.5, leading=12,
                                  textColor=MUTED, alignment=2),
}


def _p(text, style):
    return Paragraph(escape(str(text)), STYLES[style])


def _pct(value):
    return "Not available" if value is None else f"{value * 100:.2f}%"


def _mode_label(mode):
    return {"flat": "Flat", "two_stage": "Two-stage (router + specialist)"}.get(mode, mode or "Not available")


def format_timestamp(value):
    return datetime.fromisoformat(value).strftime("%d %b %Y, %H:%M:%S UTC")


def _details_table(rows, width=CONTENT_WIDTH):
    table = Table([[_p(k, "label"), _p(v, "value")] for k, v in rows],
                  colWidths=[width * 0.34, width * 0.66])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, 0), (-1, -2), 0.5, BORDER),
    ]))
    return table


def _header(record):
    title = Table([[_p(config.APP_NAME.upper(), "brand")],
                   [_p("Screening Report", "title")],
                   [_p(f"Request {record['request_id']}  |  {format_timestamp(record['created_at'])}",
                       "subtitle")]],
                  colWidths=[CONTENT_WIDTH])
    title.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 16), ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("TOPPADDING", (0, 0), (0, 0), 16), ("BOTTOMPADDING", (0, -1), (-1, -1), 16),
    ]))
    return title


def _result_card(result):
    two_stage = result["deployment_mode"] == "two_stage"
    label = "FINAL SCREENING RESULT" if two_stage else "PREDICTED CLASS"
    confidence = "STAGE 2 MODEL CONFIDENCE" if two_stage else "MODEL CONFIDENCE"
    card = Table([[_p(label, "eyebrow"), _p(confidence, "eyebrow")],
                  [_p(result["final"]["display_class"], "result"), _p(_pct(result["final"]["confidence"]), "confidence")]],
                 colWidths=[CONTENT_WIDTH * 0.65, CONTENT_WIDTH * 0.35])
    card.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), SOFT), ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 14), ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, 0), 12), ("BOTTOMPADDING", (0, -1), (-1, -1), 12),
    ]))
    return card


def _explanation_section(explanation):
    """Optional: an AI explanation that was ALREADY generated on request and saved with the record.

    PDF export never calls an AI service. The section is clearly separated from the trained
    model prediction shown above, which it does not change."""
    rows = [(label, explanation.get(key)) for key, label in (
        ("summary", "Summary"), ("confidence_explanation", "Confidence interpretation"),
        ("limitations", "Limitations"), ("safety_message", "Safety message")) if explanation.get(key)]
    if not rows:
        return []
    return [_p("AI-Assisted Result Explanation", "h2"),
            _p("AI-generated educational explanation of the trained model prediction above. It was produced "
               "from the stored result only, did not see the image, does not change the predicted class or "
               "model confidence, and is not a diagnosis.", "small"),
            Spacer(1, 4), _details_table(rows)]


def generate_report(record, image_bytes=None):
    """Return a BytesIO containing the PDF for a successful stored screening record."""
    result = record["result"]
    story = [_header(record), Spacer(1, 14), _result_card(result)]

    story += [_p("Classification", "h2")]
    if result["deployment_mode"] == "two_stage":
        rows = [("Stage 1 model", result["stage1"]["architecture"]),
                ("Stage 1 result", result["stage1"]["display_class"]),
                ("Stage 1 confidence", _pct(result["stage1"]["confidence"])),
                ("Stage 2 model", result["stage2"]["architecture"]),
                ("Stage 2 result", result["stage2"]["display_class"]),
                ("Stage 2 confidence", _pct(result["stage2"]["confidence"]))]
    else:
        rows = [("Model architecture", result["architecture"]),
                ("Classification", f"Direct {len(result['class_probabilities'])}-class classification")]
    role = ("Active strategy (deployment default)" if result.get("strategy_role", "active") == "active"
            else "Integrated alternative strategy (selected for this screening)")
    story.append(_details_table([("Strategy", _mode_label(result["deployment_mode"])), ("Strategy role", role), *rows]))

    input_rows = [
        ("Uploaded image", f"{record['input_width']} x {record['input_height']} px, {record['input_format']}, "
                           f"{record['file_size_bytes'] / 1024:.1f} KB"),
        ("Model input", " x ".join(map(str, result["model_input_size"])) + " px RGB"),
        ("Processing time", f"{result['latency_ms']:.2f} ms"),
        ("Image SHA-256", record["image_sha256"]),
    ]
    story.append(_p("Input and processing", "h2"))
    if image_bytes:
        # Details on the left, the screened image (from the short-lived memory cache) on the right.
        image_col = 52 * mm
        details_col = CONTENT_WIDTH - image_col - 8 * mm
        width, height = ImageReader(BytesIO(image_bytes)).getSize()
        scale = min(image_col / width, 46 * mm / height)
        picture = [Image(BytesIO(image_bytes), width * scale, height * scale),
                   Spacer(1, 3), _p("Screened image, shown from short-lived server memory. Not stored.", "small")]
        layout = Table([[_details_table(input_rows, details_col), picture]],
                       colWidths=[details_col + 8 * mm, image_col])
        layout.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                    ("RIGHTPADDING", (0, 0), (0, 0), 8 * mm), ("RIGHTPADDING", (1, 0), (1, 0), 0),
                                    ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
        story.append(layout)
    else:
        story.append(_details_table(input_rows))

    if record.get("explanation"):
        story += _explanation_section(record["explanation"])

    story += [_p("Important information", "h2"), _p(config.DISCLAIMER, "small"), Spacer(1, 5),
              _p("Model confidence is the model's classification score for the predicted class. It is not the "
                 "probability that a condition is present. This report is not a medical diagnosis and contains "
                 "no treatment advice.", "small")]

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 11 * mm, f"{config.APP_NAME}  |  Research and preliminary visual screening")
        canvas.drawRightString(A4[0] - 18 * mm, 11 * mm, f"Page {doc.page}")
        canvas.restoreState()

    stream = BytesIO()
    SimpleDocTemplate(stream, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                      bottomMargin=20 * mm, title=f"Screening Report {record['request_id']}",
                      author=config.APP_NAME).build(story, onFirstPage=footer, onLaterPages=footer)
    stream.seek(0)
    return stream
