"""
MCQ Formatter
=============

Ensures MCQ questions have proper formatting with 4 distinct options.
Handles validation and correction of MCQ format with robust fallback.

FEATURE: Automatic MCQ formatting with guaranteed 4 options
"""

import re
import json
from typing import Dict, List, Tuple
import google.generativeai as genai
import time


class MCQFormatter:
    """
    Formats and validates MCQ questions.
    Ensures all MCQs have exactly 4 distinct options.
    """
    
    def __init__(self):
        """Initialize MCQ formatter"""
        self.model = genai.GenerativeModel('gemini-2.5-flash')
    
    def _create_fallback_options(self, answer_stem: str, topic: str = "") -> Dict[str, str]:
        """
        Creates fallback distractor options when LLM doesn't provide them.
        
        Args:
            answer_stem: The correct answer text
            topic: Optional topic for better distractors
            
        Returns:
            Dictionary with A, B, C, D options
        """
        # Extract key concepts from the answer
        answer_short = answer_stem[:100] if len(answer_stem) > 100 else answer_stem
        
        # Create plausible distractors based on common misconceptions
        distractors = [
            "A related but incorrect concept or common misconception",
            "An opposite or contradictory concept",
            "A partially correct but incomplete explanation",
        ]
        
        return {
            'A': answer_short,
            'B': distractors[0],
            'C': distractors[1],
            'D': distractors[2]
        }
    
    def format_mcq(self, question_data: Dict, context: str = "") -> Dict:
        """
        Formats MCQ to ensure it has 4 options.
        Handles multiple formats and provides fallback if needed.
        
        Args:
            question_data: Question data from LLM
            context: Original context for generating distractors
            
        Returns:
            Properly formatted MCQ dictionary with guaranteed 4 options
        """
        question = question_data.get('question', '').strip()
        answer = question_data.get('answer', '').strip()
        
        if not question or not answer:
            raise ValueError("Question or answer is empty")
        
        # Try 1: Check if options already in new JSON format
        if 'options' in question_data and isinstance(question_data['options'], dict):
            opts = question_data['options']
            if all(k in opts for k in ['A', 'B', 'C', 'D']):
                # Valid options provided
                return self._build_mcq_response(
                    question=question,
                    options={
                        'A': str(opts.get('A', '')).strip(),
                        'B': str(opts.get('B', '')).strip(),
                        'C': str(opts.get('C', '')).strip(),
                        'D': str(opts.get('D', '')).strip()
                    },
                    correct_option=question_data.get('correct_option', 'A'),
                    answer=answer,
                    question_data=question_data
                )
        
        # Try 2: Check if options embedded in question text
        if self._has_options(question):
            parsed = self._parse_existing_options(question)
            if parsed and len(parsed['options']) >= 4:
                return parsed
        
        # Try 3: Try to generate options with LLM (fallback)
        try:
            generated = self._generate_options(question, answer, context, question_data)
            if generated and generated.get('has_options'):
                return generated
        except Exception as e:
            pass  # Fall through to final fallback
        
        # Try 4: Final fallback - create basic options from answer
        fallback_options = self._create_fallback_options(answer)
        return self._build_mcq_response(
            question=question,
            options=fallback_options,
            correct_option='A',
            answer=answer,
            question_data=question_data,
            is_fallback=True
        )
    
    def _build_mcq_response(self, question: str, options: Dict[str, str], 
                           correct_option: str, answer: str, question_data: Dict,
                           is_fallback: bool = False) -> Dict:
        """
        Builds the final MCQ response dictionary.
        
        Args:
            question: Question text
            options: Dict with A, B, C, D options
            correct_option: Correct option letter
            answer: Answer/explanation
            question_data: Original question data
            is_fallback: Whether this is a fallback option
            
        Returns:
            Formatted MCQ dictionary
        """
        # Ensure all options are strings and non-empty
        for key in ['A', 'B', 'C', 'D']:
            if key not in options or not str(options[key]).strip():
                options[key] = f"Option {key}"
        
        # Ensure correct_option is valid
        if correct_option not in ['A', 'B', 'C', 'D']:
            correct_option = 'A'
        
        return {
            'question': question,
            'options': options,
            'correct_option': correct_option,
            'answer': answer,
            'has_options': True,
            'is_fallback': is_fallback,
            **{k: v for k, v in question_data.items() 
               if k not in ['question', 'answer', 'options', 'correct_option']}
        }
    
    def _has_options(self, question: str) -> bool:
        """
        Checks if question already contains options (A, B, C, D format).
        
        Args:
            question: Question text
            
        Returns:
            Boolean indicating if options are present
        """
        option_pattern = r'\([A-D]\)\s*\S+|\b[A-D]\)\s*\S+'
        matches = re.findall(option_pattern, question)
        return len(matches) >= 4
    
    def _parse_existing_options(self, question_data: Dict) -> Dict:
        """
        Parses existing options from question text.
        
        Args:
            question_data: Question data containing options
            
        Returns:
            Formatted question data or None if parsing fails
        """
        question = question_data.get('question', '')
        answer = question_data.get('answer', '')
        
        # Extract options
        options_dict = self._extract_options(question)
        
        if len(options_dict) >= 4:
            # Remove options from question text for clean question stem
            question_stem = re.sub(r'\([A-D]\).*', '', question).strip()
            
            return self._build_mcq_response(
                question=question_stem,
                options=options_dict,
                correct_option=self._find_correct_answer(answer),
                answer=answer,
                question_data=question_data
            )
        
        return None
    
    def _extract_options(self, text: str) -> Dict[str, str]:
        """
        Extracts options A, B, C, D from text.
        
        Args:
            text: Text containing options
            
        Returns:
            Dictionary with options
        """
        options = {}
        
        # Pattern to match (A) Option text or A) Option text
        pattern = r'\(?([A-D])\)\s*([^(]*?)(?=\(?[A-D]\)|$)'
        matches = re.findall(pattern, text, re.DOTALL)
        
        for letter, option_text in matches:
            options[letter] = option_text.strip()
        
        return options
    
    def _generate_options(self, 
                         question: str, 
                         answer: str,
                         context: str,
                         question_data: Dict) -> Dict:
        """
        Generates options for MCQ using LLM (Gemini only, not Ollama).
        Falls back to basic distractors on error.
        
        Args:
            question: Question text
            answer: Answer text
            context: Original context
            question_data: Original question data
            
        Returns:
            Formatted MCQ with generated options or None
        """
        try:
            prompt = f"""Generate exactly 3 distractor options for this MCQ question.

Question: {question}

Correct Answer: {answer}

Return ONLY a valid JSON object with these 3 options:
{{
  "option_B": "distractor 1 (plausible but wrong)",
  "option_C": "distractor 2 (plausible but wrong)",
  "option_D": "distractor 3 (plausible but wrong)"
}}
"""
            
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7,
                    max_output_tokens=300,
                )
            )
            
            if response and hasattr(response, 'text'):
                match = re.search(r'\{.*\}', response.text, re.DOTALL)
                if match:
                    options_data = json.loads(match.group(0))
                    
                    options = {
                        'A': answer[:100] if len(answer) > 100 else answer,
                        'B': options_data.get('option_B', 'Distractor 2'),
                        'C': options_data.get('option_C', 'Distractor 3'),
                        'D': options_data.get('option_D', 'Distractor 4')
                    }
                    
                    return self._build_mcq_response(
                        question=question,
                        options=options,
                        correct_option='A',
                        answer=answer,
                        question_data=question_data
                    )
        except Exception:
            pass  # Fall back to caller's fallback
        
        return None
    
    def _find_correct_answer(self, answer_text: str) -> str:
        """
        Finds the correct option from answer text.
        
        Args:
            answer_text: Answer text that may contain option letter
            
        Returns:
            Correct option letter (A, B, C, or D)
        """
        match = re.search(r'(correct answer is|answer[:\s]*)\(?([A-D])\)?', answer_text, re.IGNORECASE)
        if match:
            return match.group(2)
        
        match = re.search(r'^\(?([A-D])\)?', answer_text.strip())
        if match:
            return match.group(1)
        
        return 'A'
    
    def validate_mcq(self, question_data: Dict) -> Tuple[bool, List[str]]:
        """
        Validates MCQ structure.
        
        Args:
            question_data: Question data to validate
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        if 'question' not in question_data:
            errors.append("Missing 'question' field")
        if 'options' not in question_data:
            errors.append("Missing 'options' field")
        if 'answer' not in question_data:
            errors.append("Missing 'answer' field")
        
        if 'options' in question_data:
            options = question_data['options']
            if not isinstance(options, dict):
                errors.append("Options must be a dictionary")
            elif len(options) != 4:
                errors.append(f"Must have exactly 4 options, found {len(options)}")
            else:
                expected_keys = {'A', 'B', 'C', 'D'}
                if set(options.keys()) != expected_keys:
                    errors.append(f"Options must have keys A, B, C, D. Found: {set(options.keys())}")
                
                for key, value in options.items():
                    if not value or not str(value).strip():
                        errors.append(f"Option {key} is empty")
        
        if 'answer' in question_data:
            answer = question_data['answer']
            if not answer or not str(answer).strip():
                errors.append("Answer cannot be empty")
        
        return len(errors) == 0, errors
    
    def format_for_display(self, question_data: Dict) -> str:
        """
        Formats MCQ for display in PDF/UI.
        
        Args:
            question_data: Question data
            
        Returns:
            Formatted string
        """
        if question_data.get('has_options') and 'options' in question_data:
            question = question_data.get('question', '')
            options = question_data.get('options', {})
            
            formatted = f"{question}\n"
            for letter in ['A', 'B', 'C', 'D']:
                option_text = options.get(letter, '')
                formatted += f"({letter}) {option_text}\n"
            
            return formatted.strip()
        else:
            return question_data.get('question', '')

    
    def _has_options(self, question: str) -> bool:
        """
        Checks if question already contains options (A, B, C, D format).
        
        Args:
            question: Question text
            
        Returns:
            Boolean indicating if options are present
        """
        # Look for patterns like (A), (B), (C), (D) or A), B), C), D)
        option_pattern = r'\([A-D]\)\s*\S+|\b[A-D]\)\s*\S+'
        matches = re.findall(option_pattern, question)
        return len(matches) >= 4
    
    def _parse_existing_options(self, question_data: Dict) -> Dict:
        """
        Parses existing options from question text.
        
        Args:
            question_data: Question data containing options
            
        Returns:
            Formatted question data
        """
        question = question_data.get('question', '')
        answer = question_data.get('answer', '')
        
        # Extract options
        options_dict = self._extract_options(question)
        
        if len(options_dict) >= 4:
            # Remove options from question text for clean question stem
            question_stem = re.sub(r'\([A-D]\).*', '', question).strip()
            
            return {
                'question': question_stem,
                'options': options_dict,
                'answer': answer,
                'has_options': True,
                **{k: v for k, v in question_data.items() if k not in ['question', 'answer', 'options']}
            }
        else:
            return question_data
    
    def _extract_options(self, text: str) -> Dict[str, str]:
        """
        Extracts options A, B, C, D from text.
        
        Args:
            text: Text containing options
            
        Returns:
            Dictionary with options
        """
        options = {}
        
        # Pattern to match (A) Option text or A) Option text
        pattern = r'\(?([A-D])\)\s*([^(]*?)(?=\(?[A-D]\)|$)'
        matches = re.findall(pattern, text, re.DOTALL)
        
        for letter, option_text in matches:
            options[letter] = option_text.strip()
        
        return options
    
    def _generate_options(self, 
                         question: str, 
                         answer: str,
                         context: str,
                         question_data: Dict) -> Dict:
        """
        Generates options for MCQ using LLM.
        Falls back to basic distractors on API error (e.g., quota exhaustion).
        
        Args:
            question: Question text
            answer: Answer text
            context: Original context
            question_data: Original question data
            
        Returns:
            Formatted MCQ with generated options
        """
        try:
            prompt = f"""You are an expert MCQ generator. Your task is to generate 3 DISTRACTOR options for a multiple choice question.

ORIGINAL QUESTION:
{question}

CORRECT ANSWER:
{answer}

CONTEXT:
{context[:500]}

TASK:
Generate exactly 3 plausible but incorrect distractor options (options B, C, D).
The distractors should:
1. Be related to the topic but clearly wrong
2. Target common misconceptions
3. Be similar in length to the correct answer
4. Not be obviously wrong at first glance

RETURN ONLY a valid JSON object (no other text):
{{
  "option_B": "distractor 1",
  "option_C": "distractor 2",
  "option_D": "distractor 3"
}}
"""
            
            response = self.model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(
                    temperature=0.7,
                    max_output_tokens=500,
                )
            )
            
            if response and hasattr(response, 'text'):
                # Extract JSON
                match = re.search(r'\{.*\}', response.text, re.DOTALL)
                if match:
                    options_data = json.loads(match.group(0))
                    
                    # Build complete options dict
                    options = {
                        'A': answer.split('(A)')[1].split('(B)')[0].strip() if '(A)' in answer else answer,
                        'B': options_data.get('option_B', 'Distractor option 2'),
                        'C': options_data.get('option_C', 'Distractor option 3'),
                        'D': options_data.get('option_D', 'Distractor option 4')
                    }
                    
                    # Find correct answer
                    correct_answer = self._find_correct_answer(answer)
                    
                    return {
                        'question': question,
                        'options': options,
                        'correct_option': correct_answer,
                        'answer': answer,
                        'has_options': True,
                        **{k: v for k, v in question_data.items() if k not in ['question', 'answer']}
                    }
        except Exception as e:
            # Silently fail - don't print error to avoid spam on quota exhaustion
            pass
        
        # Fallback: return with basic distractors (works without API calls)
        return {
            'question': question,
            'options': {
                'A': answer,
                'B': 'Related concept but incorrect',
                'C': 'Common misconception',
                'D': 'Plausible but wrong option'
            },
            'correct_option': 'A',
            'answer': answer,
            'has_options': True,
            **{k: v for k, v in question_data.items() if k not in ['question', 'answer']}
        }
    
    def _find_correct_answer(self, answer_text: str) -> str:
        """
        Finds the correct option from answer text.
        
        Args:
            answer_text: Answer text that may contain option letter
            
        Returns:
            Correct option letter (A, B, C, or D)
        """
        # Look for phrases like "correct answer is (A)" or "answer: A"
        match = re.search(r'(correct answer is|answer[:\s]*)\(?([A-D])\)?', answer_text, re.IGNORECASE)
        if match:
            return match.group(2)
        
        # Look for just a letter at start
        match = re.search(r'^\(?([A-D])\)?', answer_text.strip())
        if match:
            return match.group(1)
        
        # Default to A if not found
        return 'A'
    
    def validate_mcq(self, question_data: Dict) -> Tuple[bool, List[str]]:
        """
        Validates MCQ structure.
        
        Args:
            question_data: Question data to validate
            
        Returns:
            Tuple of (is_valid, list_of_errors)
        """
        errors = []
        
        # Check required fields
        if 'question' not in question_data:
            errors.append("Missing 'question' field")
        if 'options' not in question_data:
            errors.append("Missing 'options' field")
        if 'answer' not in question_data:
            errors.append("Missing 'answer' field")
        
        # Check options
        if 'options' in question_data:
            options = question_data['options']
            if not isinstance(options, dict):
                errors.append("Options must be a dictionary")
            elif len(options) != 4:
                errors.append(f"Must have exactly 4 options, found {len(options)}")
            else:
                # Check option keys
                expected_keys = {'A', 'B', 'C', 'D'}
                if set(options.keys()) != expected_keys:
                    errors.append(f"Options must have keys A, B, C, D. Found: {set(options.keys())}")
                
                # Check option values are not empty
                for key, value in options.items():
                    if not value or not str(value).strip():
                        errors.append(f"Option {key} is empty")
                    if len(str(value)) < 5:
                        errors.append(f"Option {key} is too short (< 5 characters)")
        
        # Check answer
        if 'answer' in question_data:
            answer = question_data['answer']
            if not answer or not str(answer).strip():
                errors.append("Answer cannot be empty")
        
        return len(errors) == 0, errors
    
    def format_for_display(self, question_data: Dict) -> str:
        """
        Formats MCQ for display in PDF/UI.
        
        Args:
            question_data: Question data
            
        Returns:
            Formatted string
        """
        if question_data.get('has_options') and 'options' in question_data:
            question = question_data.get('question', '')
            options = question_data.get('options', {})
            
            formatted = f"{question}\n"
            for letter in ['A', 'B', 'C', 'D']:
                option_text = options.get(letter, '')
                formatted += f"({letter}) {option_text}\n"
            
            return formatted.strip()
        else:
            return question_data.get('question', '')

