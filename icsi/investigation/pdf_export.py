"""
icsi/investigation/pdf_export.py — PDF Report Generator.
"""
import os
from typing import Dict, Any

def export_pdf(report: Dict[str, Any], output_path: str) -> str:
    """
    Exports the investigation report to a PDF file using ReportLab.
    """
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
    except ImportError:
        raise RuntimeError("ReportLab is not installed. PDF export failed.")

    doc = SimpleDocTemplate(output_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph(f"ICSI Investigation Report", styles['Title']))
    story.append(Spacer(1, 12))

    # Site Summary
    summary = report.get("site_summary", {})
    story.append(Paragraph("Site Summary", styles['Heading2']))
    story.append(Paragraph(f"<b>Total Violations:</b> {summary.get('total_violations', 0)}", styles['Normal']))
    story.append(Paragraph(f"<b>Most Frequent Violation:</b> {summary.get('most_frequent_violation', 'None')}", styles['Normal']))
    story.append(Spacer(1, 12))
    
    story.append(Paragraph("Narrative Summary:", styles['Heading3']))
    story.append(Paragraph(summary.get("narrative_summary", ""), styles['Normal']))
    story.append(Spacer(1, 24))

    # Worker Stats
    story.append(Paragraph("Worker-wise Report", styles['Heading2']))
    worker_data = [["Worker ID", "Time Observed (s)", "Compliance (%)", "Highest Risk", "Violations"]]
    
    for w in report.get("worker_report", []):
        worker_data.append([
            w.get("worker_id", ""),
            str(w.get("time_observed_s", 0)),
            f"{w.get('compliance_pct', 0):.1f}%",
            w.get("highest_risk", ""),
            str(w.get("violations_count", 0))
        ])
        
    if len(worker_data) > 1:
        t = Table(worker_data)
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(t)
    else:
        story.append(Paragraph("No workers detected.", styles['Normal']))

    doc.build(story)
    return output_path
