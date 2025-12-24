"""
Question Quality Scorer
=======================

This module evaluates the quality of generated questions using multiple criteria:

1. Grammar and Clarity (25%)
2. Semantic Relevance to Source (30%)
3. Answer Completeness (25%)
4. Question Structure (20%)

UNIQUE FEATURE: Multi-dimensional quality scoring
This is NOT in the original project - adds rigor and reliability.
"""

from typing import Dict, List
import re
import nltk
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')


class QuestionQualityScorer:
    """
    Evaluates question quality using multiple metrics.
    
    NEW FEATURE: Ensures only high-quality questions are included in exams
    """
    
    def __init__(self, quality_threshold: float = 0.6):
        """
        Initialize the quality scorer.
        
        Args:
            quality_threshold: Minimum quality score (0-1) to accept questions
        """
        self.quality_threshold = quality_threshold
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Quality check weights
        self.weights = {
            'grammar': 0.25,
            'relevance': 0.30,
            'answer_quality': 0.25,
            'structure': 0.20
        }
    
    def score_question(self, question: str, answer: str, context: str = "") -> Dict[str, any]:
        """
        Calculates comprehensive quality score for a question-answer pair.
        
        Args:
            question: Question text
            answer: Answer text
            context: Source context (optional, for relevance checking)
            
        Returns:
            Dictionary with overall score and component scores
        """
        # Calculate component scores
        grammar_score = self._check_grammar_clarity(question, answer)
        relevance_score = self._check_relevance(question, answer, context) if context else 0.8
        answer_score = self._check_answer_quality(answer)
        structure_score = self._check_question_structure(question)
        
        # Calculate weighted overall score
        overall_score = (
            grammar_score * self.weights['grammar'] +
            relevance_score * self.weights['relevance'] +
            answer_score * self.weights['answer_quality'] +
            structure_score * self.weights['structure']
        )
        
        # Determine quality level
        if overall_score >= 0.8:
            quality_level = "Excellent"
        elif overall_score >= 0.6:
            quality_level = "Good"
        elif overall_score >= 0.4:
            quality_level = "Fair"
        else:
            quality_level = "Poor"
        
        return {
            'overall_score': overall_score,
            'quality_level': quality_level,
            'is_acceptable': overall_score >= self.quality_threshold,
            'component_scores': {
                'grammar_clarity': grammar_score,
                'relevance': relevance_score,
                'answer_quality': answer_score,
                'structure': structure_score
            },
            'feedback': self._generate_feedback(grammar_score, relevance_score, 
                                               answer_score, structure_score)
        }
    
    def _check_grammar_clarity(self, question: str, answer: str) -> float:
        """
        Checks grammar and clarity of question and answer.
        
        Criteria:
        - Proper capitalization
        - Ends with question mark (for questions)
        - No excessive punctuation
        - Reasonable sentence length
        
        Returns:
            Score from 0 to 1
        """
        score = 1.0
        
        # Check question starts with capital letter
        if not question[0].isupper():
            score -= 0.2
        
        # Check question ends with question mark (unless it's an instruction)
        if not any(question.strip().endswith(p) for p in ['?', ':', '.']):
            score -= 0.2
        
        # Check for excessive punctuation
        punct_ratio = len([c for c in question if c in '!?.,;:']) / len(question)
        if punct_ratio > 0.15:
            score -= 0.2
        
        # Check sentence length (should not be too short or too long)
        q_words = len(question.split())
        if q_words < 5:
            score -= 0.2
        elif q_words > 50:
            score -= 0.1
        
        # Check answer has reasonable length
        a_words = len(answer.split())
        if a_words < 10:
            score -= 0.2
        
        return max(0.0, score)
    
    def _check_relevance(self, question: str, answer: str, context: str) -> float:
        """
        Checks semantic relevance of Q&A to source context.
        
        Uses sentence embeddings and cosine similarity.
        
        Returns:
            Relevance score from 0 to 1
        """
        if not context:
            return 0.8  # Default if no context provided
        
        try:
            # Generate embeddings
            context_emb = self.embedder.encode([context])[0]
            qa_text = f"{question} {answer}"
            qa_emb = self.embedder.encode([qa_text])[0]
            
            # Calculate cosine similarity
            similarity = cosine_similarity([context_emb], [qa_emb])[0][0]
            
            # Normalize to 0-1 range (cosine similarity is already -1 to 1, but we expect positive)
            relevance_score = (similarity + 1) / 2
            
            return float(relevance_score)
        
        except Exception as e:
            print(f"Relevance check failed: {e}")
            return 0.5
    
    def _check_answer_quality(self, answer: str) -> float:
        """
        Checks answer completeness and quality.
        
        Criteria:
        - Sufficient length
        - Proper structure
        - Informativeness (not just "yes" or "no")
        
        Returns:
            Quality score from 0 to 1
        """
        score = 1.0
        
        # Check answer length
        words = answer.split()
        word_count = len(words)
        
        if word_count < 5:
            score -= 0.5  # Very short answer
        elif word_count < 15:
            score -= 0.2  # Short answer
        
        # Check for vague answers
        vague_phrases = ['it depends', 'maybe', 'not sure', 'unclear', 'n/a', 'error']
        if any(phrase in answer.lower() for phrase in vague_phrases):
            score -= 0.3
        
        # Check for proper sentences (should have periods)
        if word_count > 15 and '.' not in answer:
            score -= 0.1
        
        # Reward structured answers (with bullet points or numbering)
        if any(marker in answer for marker in ['1.', '2.', '•', '-', '(a)', '(i)']):
            score += 0.1
        
        return max(0.0, min(1.0, score))
    
    def _check_question_structure(self, question: str) -> float:
        """
        Checks if question has proper structure.
        
        Criteria:
        - Has question word or clear instruction
        - Not too vague
        - Well-formed
        
        Returns:
            Structure score from 0 to 1
        """
        score = 1.0
        
        question_lower = question.lower()
        
        # Check for question words or instructions
        question_indicators = [
            'what', 'why', 'how', 'when', 'where', 'who', 'which',
            'define', 'explain', 'describe', 'analyze', 'compare',
            'evaluate', 'discuss', 'list', 'identify'
        ]
        
        has_indicator = any(indicator in question_lower for indicator in question_indicators)
        if not has_indicator:
            score -= 0.4
        
        # Check for vague questions
        vague_terms = ['this', 'that', 'it', 'them', 'these'] 
        # Count references without clear antecedents (simplified check)
        if question_lower.startswith(tuple(vague_terms)):
            score -= 0.2
        
        # Check for meta-references that shouldn't be in final questions
        bad_phrases = [
            'based on the text',
            'according to the context',
            'from the passage',
            'the above',
            'mentioned above'
        ]
        if any(phrase in question_lower for phrase in bad_phrases):
            score -= 0.3
        
        return max(0.0, score)
    
    def _generate_feedback(self, grammar: float, relevance: float, 
                          answer_quality: float, structure: float) -> List[str]:
        """
        Generates actionable feedback based on component scores.
        
        Args:
            Component scores
            
        Returns:
            List of feedback strings
        """
        feedback = []
        
        if grammar < 0.6:
            feedback.append("Improve grammar and clarity")
        
        if relevance < 0.6:
            feedback.append("Ensure question is relevant to source material")
        
        if answer_quality < 0.6:
            feedback.append("Provide more comprehensive answer")
        
        if structure < 0.6:
            feedback.append("Improve question structure and remove meta-references")
        
        if not feedback:
            feedback.append("Question meets quality standards")
        
        return feedback
    
    def filter_low_quality(self, questions: List[Dict[str, str]], 
                          contexts: List[str] = None) -> List[Dict[str, any]]:
        """
        Filters out low-quality questions from a list.
        
        Args:
            questions: List of question dictionaries with 'question' and 'answer'
            contexts: Optional list of source contexts
            
        Returns:
            List of questions that pass quality threshold, with scores
        """
        filtered = []
        
        for i, q_data in enumerate(questions):
            context = contexts[i] if contexts and i < len(contexts) else ""
            
            score_result = self.score_question(
                q_data['question'],
                q_data['answer'],
                context
            )
            
            if score_result['is_acceptable']:
                filtered.append({
                    **q_data,
                    'quality_score': score_result['overall_score'],
                    'quality_level': score_result['quality_level']
                })
        
        return filtered
    
    def get_quality_report(self, questions: List[Dict[str, str]]) -> Dict[str, any]:
        """
        Generates quality report for a set of questions.
        
        NEW FEATURE: Quality analytics
        
        Args:
            questions: List of question dictionaries
            
        Returns:
            Dictionary with quality statistics
        """
        if not questions:
            return {'total': 0, 'quality_distribution': {}}
        
        scores = []
        quality_levels = {'Excellent': 0, 'Good': 0, 'Fair': 0, 'Poor': 0}
        
        for q_data in questions:
            result = self.score_question(q_data['question'], q_data['answer'])
            scores.append(result['overall_score'])
            quality_levels[result['quality_level']] += 1
        
        return {
            'total_questions': len(questions),
            'average_score': np.mean(scores),
            'min_score': np.min(scores),
            'max_score': np.max(scores),
            'quality_distribution': quality_levels,
            'pass_rate': sum(1 for s in scores if s >= self.quality_threshold) / len(scores) * 100
        }
