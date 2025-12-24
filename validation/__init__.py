"""
Validation Module
=================

This module provides quality assurance for generated questions:
1. Quality scoring
2. Duplicate detection
3. Grammar and clarity checks

UNIQUE FEATURE: Comprehensive quality validation system
"""

from .quality_scorer import QuestionQualityScorer
from .duplicate_detector import DuplicateDetector

__all__ = ['QuestionQualityScorer', 'DuplicateDetector']
