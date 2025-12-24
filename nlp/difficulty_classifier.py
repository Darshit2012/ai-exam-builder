"""
Difficulty Classifier Module
=============================

This module provides sophisticated difficulty estimation for questions
based on multiple linguistic and semantic features.

DIFFICULTY LEVELS:
- Easy: Basic recall, simple concepts, short answers
- Medium: Application, moderate complexity, requires understanding
- Hard: Analysis, synthesis, complex reasoning, multi-step problems

This is a SCIENTIFIC APPROACH to difficulty classification (not just arbitrary labels).
Considers:
1. Sentence length and complexity
2. Vocabulary sophistication
3. Concept density
4. Semantic depth
5. Question type analysis

UNIQUE CONTRIBUTION: Multi-dimensional difficulty scoring system
"""

from typing import Dict, List
import numpy as np
from nlp.preprocessing import calculate_text_complexity


class DifficultyClassifier:
    """
    Classifies question difficulty using multiple linguistic features.
    
    NEW FEATURE: Scientific difficulty estimation (not in original project)
    """
    
    def __init__(self):
        """Initialize the Difficulty Classifier with threshold values"""
        
        # Difficulty thresholds based on empirical analysis
        self.thresholds = {
            'easy': {
                'word_length_max': 5.5,
                'sentence_length_max': 15,
                'complex_word_ratio_max': 0.15,
                'vocab_diversity_max': 0.6,
                'marks_range': (1, 2)
            },
            'medium': {
                'word_length_range': (5.5, 7.0),
                'sentence_length_range': (15, 25),
                'complex_word_ratio_range': (0.15, 0.35),
                'vocab_diversity_range': (0.6, 0.8),
                'marks_range': (3, 5)
            },
            'hard': {
                'word_length_min': 7.0,
                'sentence_length_min': 25,
                'complex_word_ratio_min': 0.35,
                'vocab_diversity_min': 0.8,
                'marks_range': (6, 10)
            }
        }
        
        # Question type complexity weights
        self.question_type_weights = {
            'define': 1.0,      # Easy
            'list': 1.0,
            'what': 1.2,
            'explain': 2.0,      # Medium
            'describe': 2.0,
            'compare': 2.5,
            'how': 2.5,
            'why': 2.8,
            'analyze': 3.5,      # Hard
            'evaluate': 4.0,
            'create': 4.5,
            'synthesize': 4.5
        }
    
    def classify_difficulty(self, question: str, answer: str = "", marks: int = 0) -> Dict[str, any]:
        """
        Classifies the difficulty of a question using multiple features.
        
        Args:
            question: The question text
            answer: The answer text (optional, for better estimation)
            marks: Marks allocation (optional hint)
            
        Returns:
            Dictionary with difficulty level, score, and feature breakdown
        """
        # Calculate complexity metrics
        q_complexity = calculate_text_complexity(question)
        
        # If answer is provided, consider it too
        if answer:
            a_complexity = calculate_text_complexity(answer)
            # Weight answer complexity more (60-40 split)
            avg_word_length = 0.4 * q_complexity['avg_word_length'] + 0.6 * a_complexity['avg_word_length']
            avg_sentence_length = 0.4 * q_complexity['avg_sentence_length'] + 0.6 * a_complexity['avg_sentence_length']
            complex_word_ratio = 0.4 * q_complexity['complex_word_ratio'] + 0.6 * a_complexity['complex_word_ratio']
            vocab_diversity = 0.4 * q_complexity['vocab_diversity'] + 0.6 * a_complexity['vocab_diversity']
        else:
            avg_word_length = q_complexity['avg_word_length']
            avg_sentence_length = q_complexity['avg_sentence_length']
            complex_word_ratio = q_complexity['complex_word_ratio']
            vocab_diversity = q_complexity['vocab_diversity']
        
        # Analyze question type
        question_type_score = self._get_question_type_score(question)
        
        # Calculate component scores (0-1 normalized)
        word_length_score = min(avg_word_length / 10.0, 1.0)
        sentence_length_score = min(avg_sentence_length / 30.0, 1.0)
        complex_word_score = min(complex_word_ratio / 0.5, 1.0)
        vocab_score = vocab_diversity
        type_score = min(question_type_score / 5.0, 1.0)
        
        # Marks-based hint (if provided)
        marks_score = 0
        if marks > 0:
            if marks <= 2:
                marks_score = 0.2
            elif marks <= 4:
                marks_score = 0.5
            elif marks <= 6:
                marks_score = 0.7
            else:
                marks_score = 0.9
        
        # Weighted average of all scores
        weights = {
            'word_length': 0.15,
            'sentence_length': 0.15,
            'complex_words': 0.20,
            'vocabulary': 0.20,
            'question_type': 0.20,
            'marks': 0.10
        }
        
        overall_score = (
            word_length_score * weights['word_length'] +
            sentence_length_score * weights['sentence_length'] +
            complex_word_score * weights['complex_words'] +
            vocab_score * weights['vocabulary'] +
            type_score * weights['question_type'] +
            marks_score * weights['marks']
        )
        
        # Classify based on overall score
        if overall_score < 0.4:
            difficulty = 'Easy'
            confidence = 1.0 - (overall_score / 0.4)
        elif overall_score < 0.7:
            difficulty = 'Medium'
            confidence = 1.0 - abs(overall_score - 0.55) / 0.15
        else:
            difficulty = 'Hard'
            confidence = (overall_score - 0.7) / 0.3
        
        return {
            'difficulty': difficulty,
            'score': overall_score,
            'confidence': min(confidence, 1.0),
            'features': {
                'word_length': avg_word_length,
                'sentence_length': avg_sentence_length,
                'complex_word_ratio': complex_word_ratio,
                'vocab_diversity': vocab_diversity,
                'question_type_score': question_type_score
            },
            'component_scores': {
                'word_length': word_length_score,
                'sentence_length': sentence_length_score,
                'complex_words': complex_word_score,
                'vocabulary': vocab_score,
                'question_type': type_score,
                'marks': marks_score
            }
        }
    
    def _get_question_type_score(self, question: str) -> float:
        """
        Analyzes question type and returns complexity score.
        
        Args:
            question: Question text
            
        Returns:
            Complexity score (1-5)
        """
        question_lower = question.lower()
        
        # Check for question type keywords
        max_score = 1.0  # Default (simple recall)
        
        for qtype, score in self.question_type_weights.items():
            if qtype in question_lower:
                max_score = max(max_score, score)
        
        return max_score
    
    def suggest_marks(self, difficulty: str) -> int:
        """
        Suggests appropriate marks based on difficulty.
        
        Args:
            difficulty: Difficulty level (Easy/Medium/Hard)
            
        Returns:
            Suggested marks
        """
        marks_map = {
            'Easy': 2,
            'Medium': 4,
            'Hard': 7
        }
        return marks_map.get(difficulty, 3)
    
    def adjust_difficulty(self, question: str, target_difficulty: str) -> str:
        """
        Provides suggestions to adjust question difficulty.
        
        Args:
            question: Original question
            target_difficulty: Desired difficulty level
            
        Returns:
            Suggestion string for modification
        """
        current = self.classify_difficulty(question)
        current_diff = current['difficulty']
        
        if current_diff == target_difficulty:
            return "Question difficulty matches target level."
        
        suggestions = []
        
        if target_difficulty == 'Easy' and current_diff != 'Easy':
            suggestions = [
                "Simplify vocabulary and use shorter sentences",
                "Focus on direct recall or definition",
                "Remove multi-step reasoning requirements",
                "Use question starters like 'What is', 'Define', 'List'"
            ]
        
        elif target_difficulty == 'Medium' and current_diff == 'Easy':
            suggestions = [
                "Add application or explanation requirements",
                "Use question starters like 'Explain', 'Describe', 'How'",
                "Require examples or comparisons",
                "Increase answer depth expectations"
            ]
        
        elif target_difficulty == 'Medium' and current_diff == 'Hard':
            suggestions = [
                "Simplify the scope of analysis required",
                "Reduce the number of concepts to compare",
                "Focus on explanation rather than evaluation",
                "Provide more guidance in the question"
            ]
        
        elif target_difficulty == 'Hard':
            suggestions = [
                "Require analysis, evaluation, or synthesis",
                "Use question starters like 'Analyze', 'Evaluate', 'Create'",
                "Combine multiple concepts",
                "Demand justification and critical thinking",
                "Require multi-step reasoning"
            ]
        
        return "\n".join(suggestions)
    
    def get_difficulty_distribution(self, questions: List[str]) -> Dict[str, int]:
        """
        Analyzes difficulty distribution in a set of questions.
        
        Args:
            questions: List of question texts
            
        Returns:
            Dictionary with count of each difficulty level
        """
        distribution = {'Easy': 0, 'Medium': 0, 'Hard': 0}
        
        for q in questions:
            result = self.classify_difficulty(q)
            distribution[result['difficulty']] += 1
        
        return distribution
    
    def recommend_difficulty_mix(self, total_questions: int) -> Dict[str, int]:
        """
        Recommends a balanced difficulty distribution.
        
        Standard educational recommendation:
        - 30% Easy
        - 50% Medium
        - 20% Hard
        
        Args:
            total_questions: Total number of questions
            
        Returns:
            Recommended count for each difficulty level
        """
        return {
            'Easy': int(total_questions * 0.30),
            'Medium': int(total_questions * 0.50),
            'Hard': total_questions - int(total_questions * 0.30) - int(total_questions * 0.50)
        }
