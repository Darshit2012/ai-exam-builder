"""
NLP Module for Advanced Question Analysis
==========================================

This module provides Natural Language Processing capabilities for:
- Text preprocessing and concept extraction
- Bloom's Taxonomy classification
- Question difficulty estimation
- Semantic analysis and keyword extraction

Author: B.Tech AI Final Year Project
"""

from .preprocessing import preprocess_text, extract_concepts
from .bloom_classifier import BloomTaxonomyClassifier
from .difficulty_classifier import DifficultyClassifier

__all__ = [
    'preprocess_text',
    'extract_concepts',
    'BloomTaxonomyClassifier',
    'DifficultyClassifier'
]
