"""
PDF Handler Module - FIXED VERSION
===================================

Handles PDF generation for question papers and answer keys.
"""

from fpdf import FPDF
from typing import List, Dict
from datetime import datetime


def create_pdf(title: str, content: List[str]) -> bytes:
    """
    Creates a simple PDF document from a list of strings and returns it as bytes.

    Provided for backward compatibility with modules importing `create_pdf`.

    Args:
        title: The title of the document.
        content: A list of strings, each rendered as a paragraph.

    Returns:
        bytes: The generated PDF file as a byte string.
    """
    pdf = FPDF()
    pdf.add_page()

    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, str(title), 0, 1, 'C')
    pdf.ln(8)

    # Body
    pdf.set_font("Arial", '', 12)
    for item in content or []:
        # Defensive encoding to avoid Unicode issues
        cleaned = str(item)
        cleaned = cleaned.encode('latin-1', 'replace').decode('latin-1')
        if len(cleaned) > 120:
            pdf.multi_cell(0, 6, cleaned)
        else:
            pdf.cell(0, 6, cleaned, 0, 1)
        pdf.ln(2)

    return bytes(pdf.output(dest='S'))


class PDFExporter:
    """Enhanced PDF export with better formatting."""
    
    @staticmethod
    def _wrap_overlong_words(text: str, max_word_len: int = 40) -> str:
        """Insert spaces into very long tokens to avoid FPDF width errors."""
        wrapped = []
        for word in text.split():
            if len(word) > max_word_len:
                chunks = [word[i:i + max_word_len] for i in range(0, len(word), max_word_len)]
                wrapped.append(" ".join(chunks))
            else:
                wrapped.append(word)
        return " ".join(wrapped)
    
    @staticmethod
    def sanitize_text(text: str) -> str:
        """Sanitize text to remove Unicode characters."""
        replacements = {
            '•': '-', '●': '*', '○': 'o',
            '✓': '+', '✔': '+', '✗': 'x', '✘': 'x',
            '→': '->', '←': '<-', '↑': '^', '↓': 'v',
            '═': '=', '─': '-', '│': '|',
            '╔': '+', '║': '|', '╚': '+', '╗': '+', '╝': '+',
            '╠': '+', '╣': '+', '╦': '+', '╩': '+', '╬': '+',
            '"': '"', '"': '"', ''': "'", ''': "'",
            '—': '--', '–': '-', '…': '...',
            '°': 'deg', '±': '+/-', '×': 'x', '÷': '/',
        }
        
        for unicode_char, ascii_char in replacements.items():
            text = text.replace(unicode_char, ascii_char)
        
        text = text.encode('latin-1', 'replace').decode('latin-1')
        return text
    
    def __init__(self, include_metadata: bool = True):
        self.include_metadata = include_metadata
    
    def create_question_paper(self, 
                             questions: List[Dict],
                             title: str = "Examination Question Paper",
                             subject: str = "",
                             exam_date: str = None) -> bytes:
        """Creates a formatted question paper PDF."""
        pdf = FPDF()
        pdf.add_page()
        pdf.set_left_margin(12)
        pdf.set_right_margin(12)
        
        # Header
        pdf.set_font("Arial", 'B', 18)
        pdf.cell(0, 10, title, 0, 1, 'C')
        
        if subject:
            pdf.set_font("Arial", 'B', 14)
            pdf.cell(0, 8, f"Subject: {subject}", 0, 1, 'C')
        
        if exam_date or self.include_metadata:
            pdf.set_font("Arial", '', 10)
            date_str = exam_date or datetime.now().strftime("%B %d, %Y")
            pdf.cell(0, 6, f"Date: {date_str}", 0, 1, 'C')
        
        pdf.ln(10)
        
        # Instructions
        pdf.set_font("Arial", 'B', 11)
        pdf.cell(0, 6, "Instructions:", 0, 1)
        pdf.set_font("Arial", '', 10)
        pdf.multi_cell(0, 5, "1. Answer all questions.\n2. Write clearly.\n3. Marks are indicated for each question.")
        pdf.ln(8)
        
        # Questions
        for i, q_data in enumerate(questions):
            question_num = i + 1
            question = q_data.get('question', '')
            marks = q_data.get('marks', 0)
            qtype = q_data.get('question_type', '')
            
            # Question number and marks
            pdf.set_font("Arial", 'B', 11)
            q_text = f"Q{question_num}. {question} ({marks} Mark{'s' if marks != 1 else ''})"
            q_text = self.sanitize_text(q_text)
            q_text = self._wrap_overlong_words(q_text, max_word_len=50)
            pdf.multi_cell(0, 6, q_text)
            
            # For MCQs, include options
            if qtype == 'MCQ' and (q_data.get('has_options') or q_data.get('options')):
                options = q_data.get('options') or {}
                if isinstance(options, dict) and len(options) >= 4:
                    pdf.set_font("Arial", '', 9)
                    
                    # Indent options
                    current_left = pdf.l_margin
                    pdf.set_left_margin(current_left + 5)
                    avail_width = max(20, pdf.w - pdf.l_margin - pdf.r_margin)
                    
                    for letter in ['A', 'B', 'C', 'D']:
                        if letter in options:
                            opt_text = str(options.get(letter, '')).strip()
                            if opt_text:
                                if len(opt_text) > 120:
                                    opt_text = opt_text[:117] + "..."
                                
                                opt_line = f"({letter}) {opt_text}"
                                opt_line = self.sanitize_text(opt_line)
                                opt_line = self._wrap_overlong_words(opt_line, max_word_len=40)
                                pdf.multi_cell(avail_width, 4, opt_line)
                    
                    pdf.set_left_margin(current_left)
                    pdf.ln(2)
            
            pdf.ln(8)
        
        return bytes(pdf.output(dest='S'))
    
    def create_answer_key(self,
                         answers: List[Dict],
                         title: str = "Answer Key",
                         include_marking_scheme: bool = True) -> bytes:
        """Creates a formatted answer key PDF."""
        pdf = FPDF()
        pdf.set_left_margin(12)
        pdf.set_right_margin(12)
        pdf.add_page()
        
        # Header
        pdf.set_font("Arial", 'B', 18)
        pdf.cell(0, 10, title, 0, 1, 'C')
        pdf.ln(10)
        
        # Answers
        for i, a_data in enumerate(answers):
            answer_num = i + 1
            answer = a_data.get('answer', '')
            marks = a_data.get('marks', 0)
            qtype = a_data.get('question_type', '')
            
            # Answer header
            pdf.set_font("Arial", 'B', 11)
            header = f"A{answer_num}. ({marks} Mark{'s' if marks != 1 else ''})"
            pdf.cell(0, 6, header, 0, 1)
            
            # For MCQs, show correct option
            if qtype == 'MCQ' and 'correct_option' in a_data:
                pdf.set_font("Arial", 'B', 11)
                correct_opt = a_data.get('correct_option', '?')
                pdf.cell(0, 6, f"Correct Option: {correct_opt}", 0, 1)
                pdf.ln(2)
            
            # Answer content
            pdf.set_font("Arial", '', 10)
            answer_text = self.sanitize_text(str(answer))
            if len(answer_text) > 400:
                answer_text = answer_text[:397] + "..."
            pdf.multi_cell(0, 5, answer_text)
            
            pdf.ln(6)
        
        return bytes(pdf.output(dest='S'))
    
    def create_exam_with_explanations(self,
                                     questions: List[Dict],
                                     explanations: List[Dict],
                                     title: str = "Adaptive Exam") -> bytes:
        """Creates an exam PDF with explanations."""
        pdf = FPDF()
        pdf.set_left_margin(15)
        pdf.set_right_margin(15)
        pdf.add_page()
        
        # Header
        pdf.set_font("Arial", 'B', 16)
        pdf.cell(0, 10, title, 0, 1, 'C')
        pdf.ln(10)
        
        # Questions with explanations
        for i, (q_data, exp_data) in enumerate(zip(questions, explanations)):
            question_num = i + 1
            question = q_data.get('question', '')
            marks = q_data.get('marks', 0)
            
            if pdf.get_y() > 250:
                pdf.add_page()
            
            # Question
            pdf.set_font("Arial", 'B', 11)
            q_text = f"Q{question_num}. {question} ({marks} marks)"
            q_text = self.sanitize_text(q_text)
            pdf.multi_cell(0, 6, q_text)
            
            # Explanation
            try:
                pdf.set_font("Arial", 'I', 9)
                pdf.set_text_color(100, 100, 100)
                exp_text = exp_data.get('summary', '')
                if exp_text:
                    exp_text = str(exp_text)[:150].strip()
                    exp_text = self.sanitize_text(exp_text)
                    exp_text = f"[Rationale: {exp_text}...]"
                    
                    pdf.set_font("Arial", 'I', 8)
                    pdf.cell(0, 5, exp_text, 0, 1)
                pdf.set_text_color(0, 0, 0)
            except Exception:
                pdf.set_text_color(0, 0, 0)
                pass
            
            pdf.ln(6)
        
        return bytes(pdf.output(dest='S'))
    
    def create_answer_sheet_template(self, content: str, filename: str) -> bytes:
        """Creates answer sheet template from text content."""
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", '', 10)
        pdf.set_left_margin(10)
        pdf.set_right_margin(10)
        
        content = self.sanitize_text(content)
        
        for line in content.split('\n'):
            line = line.encode('ascii', 'replace').decode('ascii')
            
            if line.startswith('=') or line.startswith('-'):
                pdf.ln(3)
            elif line.startswith('+') or line.startswith('|'):
                pdf.ln(2)
            else:
                if len(line) > 100:
                    pdf.multi_cell(0, 5, line)
                else:
                    pdf.cell(0, 5, line, 0, 1)
        
        return bytes(pdf.output(dest='S'))
