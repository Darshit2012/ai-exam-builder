"""
Answer Sheet Template Generator
================================

Generates OMR sheets and answer templates for different question types.

FEATURE: Professional answer sheet generation
"""

from typing import List, Dict
from utils.pdf_handler import PDFExporter


class AnswerSheetGenerator:
    """
    Generates answer sheets for different exam formats.
    """
    
    def __init__(self):
        """Initialize answer sheet generator"""
        self.pdf_exporter = PDFExporter()
    
    def create_mcq_omr_sheet(self, num_questions: int, filename: str = "MCQ_OMR_Sheet.pdf") -> bytes:
        """
        Creates MCQ OMR (Optical Mark Reader) sheet.
        
        Args:
            num_questions: Number of MCQ questions
            filename: Output filename
            
        Returns:
            PDF bytes
        """
        content = f"""
MULTIPLE CHOICE QUESTION ANSWER SHEET
{"="*50}

Instructions:
- Mark one correct answer for each question using the corresponding circle
- Use HB pencil or blue/black pen only
- Darken the circle completely

Roll No: ________________     Date: ______________
Name: ________________________________

ANSWER KEY:

"""
        
        # Add answer circles for each question
        questions_per_row = 4
        for i in range(1, num_questions + 1):
            if (i - 1) % questions_per_row == 0:
                content += f"\n{' '*5}"
            
            content += f"Q{i:2d}:  ○A  ○B  ○C  ○D  |  "
        
        content += f"""

STUDENT SIGNATURE: ________________     DATE: ______________

EXAMINER REMARKS:
_________________________________________________________________
_________________________________________________________________

OFFICIAL USE:
Total Attempted: _____ out of {num_questions}
Total Correct: _____ 
Score: _____/{num_questions * 1}
"""
        
        return self.pdf_exporter.create_answer_sheet_template(content, filename)
    
    def create_short_answer_template(self, 
                                      questions: List[Dict],
                                      filename: str = "Short_Answer_Template.pdf") -> bytes:
        """
        Creates answer sheet for short answer questions.
        
        Args:
            questions: List of question data
            filename: Output filename
            
        Returns:
            PDF bytes
        """
        content = f"""
SHORT ANSWER QUESTION ANSWER SHEET
{"="*60}

Roll No: ________________     Date: ______________
Name: ________________________________
Subject: _____________________________

INSTRUCTIONS:
- Answer must be written in the space provided below each question
- Write neatly and clearly
- Use only blue/black pen
- Maximum 5 sentences per answer

{'='*60}
"""
        
        for i, question in enumerate(questions, 1):
            marks = question.get('marks', 2)
            content += f"""
Q{i}. [{marks} marks]
{question.get('question', '')}

ANSWER:
{chr(10) * 3}
_________________________________________________________________
_________________________________________________________________
_________________________________________________________________

"""
        
        return self.pdf_exporter.create_answer_sheet_template(content, filename)
    
    def create_long_answer_template(self,
                                     questions: List[Dict],
                                     filename: str = "Long_Answer_Template.pdf") -> bytes:
        """
        Creates answer sheet for long answer questions.
        
        Args:
            questions: List of question data
            filename: Output filename
            
        Returns:
            PDF bytes
        """
        content = f"""
LONG ANSWER QUESTION ANSWER SHEET
{"="*60}

Roll No: ________________     Date: ______________
Name: ________________________________
Subject: _____________________________

INSTRUCTIONS:
- Answer must be comprehensive and well-structured
- Support your answer with examples and explanations
- Write neatly with proper margins
- Use only blue/black pen

{'='*60}
"""
        
        for i, question in enumerate(questions, 1):
            marks = question.get('marks', 5)
            content += f"""
Q{i}. [{marks} marks]
{question.get('question', '')}

ANSWER:
{chr(10) * 8}
_________________________________________________________________
_________________________________________________________________
_________________________________________________________________
_________________________________________________________________
_________________________________________________________________
_________________________________________________________________
_________________________________________________________________
_________________________________________________________________

"""
        
        return self.pdf_exporter.create_answer_sheet_template(content, filename)
    
    def create_mixed_answer_template(self,
                                      mcq_questions: List[Dict],
                                      short_questions: List[Dict],
                                      long_questions: List[Dict],
                                      filename: str = "Answer_Template.pdf") -> bytes:
        """
        Creates mixed answer sheet for all question types.
        
        Args:
            mcq_questions: MCQ questions
            short_questions: Short answer questions
            long_questions: Long answer questions
            filename: Output filename
            
        Returns:
            PDF bytes
        """
        content = f"""
COMPLETE ANSWER SHEET
{"="*60}

Roll No: ________________     Date: ______________
Name: ________________________________
Subject: _____________________________

{'='*60}
PART A: MULTIPLE CHOICE QUESTIONS
{"="*60}

Questions per row: 4

"""
        
        # MCQ Section
        for i, question in enumerate(mcq_questions, 1):
            if (i - 1) % 4 == 0:
                content += f"\n{' '*5}"
            content += f"Q{i}:  ○A  ○B  ○C  ○D  |  "
        
        content += f"""

{'='*60}
PART B: SHORT ANSWER QUESTIONS
{"="*60}

"""
        
        # Short answer section
        for i, question in enumerate(short_questions, 1):
            marks = question.get('marks', 2)
            content += f"""
Q{i}. [{marks} marks]
{question.get('question', '')}

ANSWER:
_________________________________________________________________
_________________________________________________________________

"""
        
        content += f"""
{'='*60}
PART C: LONG ANSWER QUESTIONS
{"="*60}

"""
        
        # Long answer section
        for i, question in enumerate(long_questions, 1):
            marks = question.get('marks', 5)
            content += f"""
Q{i}. [{marks} marks]
{question.get('question', '')}

ANSWER:
_________________________________________________________________
_________________________________________________________________
_________________________________________________________________
_________________________________________________________________

"""
        
        return self.pdf_exporter.create_answer_sheet_template(content, filename)
    
    def create_evaluation_rubric(self, questions: List[Dict], filename: str = "Evaluation_Rubric.pdf") -> bytes:
        """
        Creates evaluation rubric for examiners.
        
        Args:
            questions: List of questions with expected answers
            filename: Output filename
            
        Returns:
            PDF bytes
        """
        def _bloom_focus(level: str) -> str:
            mapping = {
                'Remember': 'Focus on factual recall and correct identification.',
                'Understand': 'Focus on clear explanation and correct interpretation.',
                'Apply': 'Focus on correct application of concepts to a scenario.',
                'Analyze': 'Focus on structure, comparison, and logical breakdown.',
                'Evaluate': 'Focus on justified judgment and evidence-backed reasoning.',
                'Create': 'Focus on originality, structure, and coherent synthesis.'
            }
            return mapping.get(level, 'Focus on alignment with the intended cognitive level.')

        def _allocate_marks(categories: List[str], proportions: List[float], total: int) -> List[int]:
            # Convert proportions to integer marks summing to total
            base = [int(total * p) for p in proportions]
            diff = total - sum(base)
            i = 0
            while diff > 0 and categories:
                base[i % len(base)] += 1
                diff -= 1
                i += 1
            # Ensure at least 1 mark for any non-zero total
            if total > 0:
                for idx in range(len(base)):
                    if base[idx] == 0:
                        # Borrow from largest bucket
                        j = max(range(len(base)), key=lambda k: base[k])
                        if base[j] > 1:
                            base[j] -= 1
                            base[idx] += 1
            return base

        def _short_answer_scheme(bloom: str, difficulty: str, marks: int):
            categories = ['Accuracy', 'Key Points Coverage', 'Clarity/Organization']
            proportions = [0.4, 0.4, 0.2]
            if bloom in ['Analyze', 'Evaluate', 'Create']:
                # Add reasoning weight for higher-order levels
                categories.append('Reasoning/Justification')
                proportions = [0.35, 0.3, 0.15, 0.2]
            # Slightly increase rigor for Hard
            if difficulty == 'Hard':
                proportions = [p * 1.05 for p in proportions]
                s = sum(proportions)
                proportions = [p / s for p in proportions]
            alloc = _allocate_marks(categories, proportions, marks)
            return list(zip(categories, alloc))

        def _long_answer_scheme(bloom: str, difficulty: str, marks: int):
            categories = ['Structure & Organization', 'Depth & Coverage', 'Analysis/Critical Thinking', 'Examples/Evidence']
            proportions = [0.2, 0.4, 0.2, 0.2]
            if bloom == 'Analyze':
                proportions = [0.2, 0.35, 0.25, 0.2]
            elif bloom == 'Evaluate':
                proportions = [0.2, 0.35, 0.3, 0.15]
            elif bloom == 'Create':
                categories = ['Structure & Organization', 'Originality/Design Quality', 'Depth & Coverage', 'Examples/Evidence']
                proportions = [0.25, 0.25, 0.3, 0.2]
            if difficulty == 'Hard':
                proportions = [p * 1.05 for p in proportions]
                s = sum(proportions)
                proportions = [p / s for p in proportions]
            alloc = _allocate_marks(categories, proportions, marks)
            return list(zip(categories, alloc))

        def _mcq_scheme(marks: int, bloom: str):
            if marks <= 1:
                return [('Correct Option Selected', 1)]
            # For multi-mark MCQs, reward justification for higher-order levels
            if bloom in ['Analyze', 'Evaluate', 'Create']:
                categories = ['Correct Option Selected', 'Justification/Reasoning']
                proportions = [0.6, 0.4]
            else:
                categories = ['Correct Option Selected', 'Brief Explanation']
                proportions = [0.7, 0.3]
            alloc = _allocate_marks(categories, proportions, marks)
            return list(zip(categories, alloc))

        content = """
EXAMINATION EVALUATION RUBRIC
=============================

Instructions for Examiners:
1. Use this rubric to ensure consistent marking per question.
2. Award partial marks according to the criteria listed.
3. Align evaluation focus with Bloom level and difficulty.
4. Record total marks clearly and note special cases.

"""
        
        for i, question in enumerate(questions, 1):
            marks = question.get('marks', 1)
            difficulty = question.get('difficulty', 'Medium')
            bloom_level = question.get('bloom_level', 'Understand')
            
            q_text = question.get('question', '')
            q_type = question.get('question_type', 'Short Answer')
            content += f"""
{'='*60}
Question {i} | Type: {q_type} | Marks: {marks} | Difficulty: {difficulty} | Bloom: {bloom_level}
{'='*60}

Bloom-Aligned Focus:
- {_bloom_focus(bloom_level)}

Question:
{q_text}

Expected Answer / Marking Scheme:
{question.get('answer', '')}

"""

            # Type-specific rubric and breakdown
            if q_type == 'MCQ':
                options = question.get('options', {})
                correct_opt = question.get('correct_option')
                if options:
                    content += "Options:\n"
                    for letter in ['A', 'B', 'C', 'D']:
                        if letter in options:
                            content += f"({letter}) {options.get(letter, '')}\n"
                if correct_opt:
                    content += f"\nCorrect Option: {correct_opt}\n"
                content += "\nEvaluation Criteria:\n"
                scheme = _mcq_scheme(marks, bloom_level)
                for name, pts in scheme:
                    content += f"- {name}: {pts} mark{'s' if pts != 1 else ''}\n"
                if marks <= 1:
                    content += "\nMarks Policy:\n  + Full marks (1): Correct option selected\n  x Zero: Incorrect or multiple selections\n"
                else:
                    content += "\nMarks Policy:\n  + Full marks: Correct option with sound reasoning\n  + Partial: Correct option with weak/partial reasoning\n  x Zero: Incorrect option\n"
            elif q_type == 'Long Answer':
                content += "Evaluation Criteria:\n"
                scheme = _long_answer_scheme(bloom_level, difficulty, marks)
                for name, pts in scheme:
                    content += f"- {name}: {pts} mark{'s' if pts != 1 else ''}\n"
                content += "\nMarks Policy:\n  + Full marks: Comprehensive, well-structured answer aligned with Bloom focus\n  + Partial: Missing elements but demonstrates correct direction\n  x Zero: Incorrect or no attempt\n"
            else:  # Short Answer (default)
                content += "Evaluation Criteria:\n"
                scheme = _short_answer_scheme(bloom_level, difficulty, marks)
                for name, pts in scheme:
                    content += f"- {name}: {pts} mark{'s' if pts != 1 else ''}\n"
                content += "\nMarks Policy:\n  + Full marks: Accurate, concise answer covering key points\n  + Partial: Minor omissions or clarity issues\n  x Zero: Incorrect or no attempt\n"

            content += "\nExaminer Notes:\n_________________________________________________________________\n\n"
        
        return self.pdf_exporter.create_answer_sheet_template(content, filename)
