import os
from datetime import datetime
from typing import List
import logging
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors

from app.models.schemas import ErrorInstance, VideoAnalysisResult
from app.core.config import settings

logger = logging.getLogger(__name__)

class ReportGenerator:
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()

    def _setup_custom_styles(self):
        """Setup custom styles for the PDF report."""
        self.title_style = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=18,
            spaceAfter=30,
            alignment=1,  # Center alignment
            textColor=colors.darkblue
        )

        self.heading_style = ParagraphStyle(
            'CustomHeading',
            parent=self.styles['Heading2'],
            fontSize=14,
            spaceAfter=12,
            textColor=colors.darkred
        )

        self.error_style = ParagraphStyle(
            'ErrorStyle',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=6,
            leftIndent=20,
            textColor=colors.black
        )

        self.summary_style = ParagraphStyle(
            'SummaryStyle',
            parent=self.styles['Normal'],
            fontSize=12,
            spaceAfter=8,
            textColor=colors.darkgreen
        )

    def generate_report(self, analysis_result: VideoAnalysisResult) -> str:
        """
        Generate a comprehensive PDF report for video analysis.

        Args:
            analysis_result: VideoAnalysisResult containing all analysis data

        Returns:
            str: Path to the generated PDF report
        """
        try:
            # Generate unique filename
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_name_clean = self._clean_filename(analysis_result.video_name)
            report_filename = f"{video_name_clean}_analysis_{timestamp}.pdf"
            report_path = os.path.join(settings.REPORTS_DIR, report_filename)

            # Create PDF document
            doc = SimpleDocTemplate(
                report_path,
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=18
            )

            # Build content
            story = []
            story.extend(self._create_header(analysis_result))
            story.extend(self._create_summary_section(analysis_result))
            story.extend(self._create_detailed_errors_section(analysis_result.detailed_errors))
            story.extend(self._create_statistics_section(analysis_result))
            story.extend(self._create_footer())

            # Build PDF
            doc.build(story)

            logger.info(f"Generated report: {report_path}")
            return report_path

        except Exception as e:
            logger.error(f"Failed to generate report: {e}")
            raise

    def _create_header(self, analysis_result: VideoAnalysisResult) -> List:
        """Create the header section of the report."""
        story = []

        # Title
        title_text = f"{analysis_result.video_name.upper()}_ANALYSIS"
        story.append(Paragraph(title_text, self.title_style))
        story.append(Spacer(1, 20))

        # Analysis metadata
        metadata_data = [
            ['Video Name:', analysis_result.video_name],
            ['Analysis Date:', analysis_result.analysis_timestamp.strftime("%Y-%m-%d %H:%M:%S")],
            ['Video Duration:', f"{analysis_result.total_duration:.2f} seconds"],
            ['Genuinity Score:', f"{analysis_result.genuinity_score:.2f}/10.0"],
            ['Total Penalty:', f"{analysis_result.total_penalty:.2f}"]
        ]

        metadata_table = Table(metadata_data, colWidths=[2.2*inch, 2.8*inch])
        metadata_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))

        story.append(metadata_table)
        story.append(Spacer(1, 30))

        return story

    def _create_summary_section(self, analysis_result: VideoAnalysisResult) -> List:
        """Create the summary section showing error counts and times."""
        story = []

        story.append(Paragraph("ERROR SUMMARY", self.heading_style))

        if not analysis_result.errors_summary:
            story.append(Paragraph("No errors detected during analysis.", self.summary_style))
            story.append(Spacer(1, 20))
            return story

        # Create summary table
        summary_data = [['Error Type', 'Count', 'Total Time (s)', 'Max Duration (s)']]

        for error_type, stats in analysis_result.errors_summary.items():
            # Format error type with better wrapping
            formatted_error_type = error_type.replace('_', ' ').title()
            # Wrap long error type names
            if len(formatted_error_type) > 20:
                words = formatted_error_type.split()
                if len(words) > 2:
                    mid = len(words) // 2
                    formatted_error_type = ' '.join(words[:mid]) + '<br/>' + ' '.join(words[mid:])

            summary_data.append([
                Paragraph(formatted_error_type, self.styles['Normal']),
                str(int(stats['count'])),
                f"{stats['total_time']:.2f}",
                f"{stats['max_time']:.2f}"
            ])

        summary_table = Table(summary_data, colWidths=[3.0*inch, 0.8*inch, 1.0*inch, 1.0*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.darkblue),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))

        story.append(summary_table)
        story.append(Spacer(1, 30))

        return story

    def _create_detailed_errors_section(self, detailed_errors: List[ErrorInstance]) -> List:
        """Create the detailed errors section with timestamps."""
        story = []

        story.append(Paragraph("DETAILED ERROR TIMELINE", self.heading_style))

        if not detailed_errors:
            story.append(Paragraph("No errors detected during analysis.", self.summary_style))
            story.append(Spacer(1, 20))
            return story

        # Group errors by type for better organization
        errors_by_type = {}
        for error in detailed_errors:
            if error.error_type not in errors_by_type:
                errors_by_type[error.error_type] = []
            errors_by_type[error.error_type].append(error)

        # Create table for better formatting
        error_data = [['Error Type', 'Start Time', 'End Time', 'Duration (s)']]

        for error in detailed_errors:
            from_time = self._format_time(error.from_time)
            to_time = self._format_time(error.to_time)
            duration = error.to_time - error.from_time

            # Format error type for better readability
            error_type_formatted = error.error_type.replace('_', ' ').title()

            error_data.append([
                error_type_formatted,
                from_time,
                to_time,
                f"{duration:.2f}"
            ])

        error_table = Table(error_data, colWidths=[2.0*inch, 1.2*inch, 1.2*inch, 1.0*inch])
        error_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.darkred),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('BACKGROUND', (0, 1), (-1, -1), colors.lightcyan),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.lightcyan, colors.white])
        ]))

        story.append(error_table)
        story.append(Spacer(1, 15))

        return story

    def _create_statistics_section(self, analysis_result: VideoAnalysisResult) -> List:
        """Create additional statistics section."""
        story = []

        story.append(Paragraph("ANALYSIS STATISTICS", self.heading_style))

        # Calculate additional stats
        total_errors = len(analysis_result.detailed_errors)
        error_rate = (total_errors / analysis_result.total_duration) * 60 if analysis_result.total_duration > 0 else 0

        stats_data = [
            ['Total Errors Detected:', str(total_errors)],
            ['Error Rate:', f"{error_rate:.2f} errors/minute"],
            ['Analysis Quality:', self._get_quality_rating(analysis_result.genuinity_score)],
            ['Recommendation:', self._get_recommendation(analysis_result.genuinity_score)]
        ]

        stats_table = Table(stats_data, colWidths=[2.2*inch, 2.8*inch])
        stats_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightgrey),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))

        story.append(stats_table)
        story.append(Spacer(1, 20))

        return story

    def _create_footer(self) -> List:
        """Create the footer section."""
        story = []

        footer_text = (
            "<br/><br/>"
            "---<br/>"
            "This report was generated by the Video Proctoring System.<br/>"
            f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}<br/>"
            "For questions or support, please contact the system administrator."
        )

        footer_style = ParagraphStyle(
            'Footer',
            parent=self.styles['Normal'],
            fontSize=9,
            textColor=colors.grey,
            alignment=1  # Center alignment
        )

        story.append(Paragraph(footer_text, footer_style))

        return story

    def _format_time(self, seconds: float) -> str:
        """Format time in seconds to HH:MM:SS format."""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def _clean_filename(self, filename: str) -> str:
        """Clean filename for use in file paths."""
        # Remove extension if present
        if '.' in filename:
            filename = filename.rsplit('.', 1)[0]

        # Replace problematic characters
        import re
        filename = re.sub(r'[^\w\-_.]', '_', filename)
        return filename

    def _get_quality_rating(self, score: float) -> str:
        """Get quality rating based on genuinity score."""
        if score >= 9.0:
            return "Excellent"
        elif score >= 7.0:
            return "Good"
        elif score >= 5.0:
            return "Fair"
        elif score >= 3.0:
            return "Poor"
        else:
            return "Very Poor"

    def _get_recommendation(self, score: float) -> str:
        """Get recommendation based on genuinity score."""
        if score >= 8.0:
            return "Candidate appears trustworthy"
        elif score >= 6.0:
            return "Minor concerns, review recommended"
        elif score >= 4.0:
            return "Moderate concerns, manual review required"
        else:
            return "Significant concerns, detailed investigation required"