"""
Generation Module
=================

Advanced question generation system with:
1. Bloom's Taxonomy-aware generation
2. Difficulty-aware generation
3. MCQ and descriptive question generation
4. Template-based and creative generation

Enhancement over original: Pedagogically-grounded generation
"""

from .question_generator import QuestionGenerator
from .mcq_generator import MCQGenerator
from .descriptive_generator import DescriptiveGenerator

__all__ = ['QuestionGenerator', 'MCQGenerator', 'DescriptiveGenerator']
