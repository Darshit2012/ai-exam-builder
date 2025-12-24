"""
Analytics Module
================

Provides visualization and metrics for:
1. Question quality distribution
2. Difficulty distribution charts
3. Bloom's Taxonomy coverage

UNIQUE FEATURE: Quality analytics dashboard
"""

from .dashboard import (create_difficulty_distribution_chart,
                       create_bloom_distribution_chart,
                       create_question_quality_chart)

__all__ = ['create_difficulty_distribution_chart', 
           'create_bloom_distribution_chart',
           'create_question_quality_chart']
