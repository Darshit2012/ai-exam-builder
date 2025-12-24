"""
Bloom's Taxonomy Classifier
============================

This module implements Bloom's Taxonomy classification for educational questions.

BLOOM'S TAXONOMY LEVELS:
1. Remember (Knowledge) - Recall facts and basic concepts
2. Understand (Comprehension) - Explain ideas or concepts
3. Apply (Application) - Use information in new situations
4. Analyze (Analysis) - Draw connections among ideas
5. Evaluate (Synthesis) - Justify a decision or course of action
6. Create (Evaluation) - Produce new or original work

This is a UNIQUE FEATURE not in the original project!
Makes the project pedagogically grounded and academically rigorous.
"""

from typing import Dict, List
import re


class BloomTaxonomyClassifier:
    """
    Classifies questions and generates questions based on Bloom's Taxonomy levels.
    
    NEW FEATURE: Adds pedagogical rigor to question generation.
    """
    
    # Bloom's taxonomy levels with their characteristics
    BLOOM_LEVELS = {
        'Remember': {
            'level': 1,
            'description': 'Recall facts and basic concepts',
            'keywords': ['define', 'identify', 'list', 'name', 'recall', 'state', 
                        'what', 'who', 'when', 'where', 'label', 'match', 'select'],
            'question_starters': [
                'What is',
                'Define',
                'List',
                'Identify',
                'Name',
                'State',
                'Recall'
            ],
            'marks_range': (1, 2)
        },
        'Understand': {
            'level': 2,
            'description': 'Explain ideas or concepts',
            'keywords': ['describe', 'explain', 'summarize', 'paraphrase', 'interpret',
                        'classify', 'compare', 'discuss', 'distinguish', 'why'],
            'question_starters': [
                'Explain',
                'Describe',
                'Summarize',
                'Interpret',
                'Discuss',
                'Why does'
            ],
            'marks_range': (2, 4)
        },
        'Apply': {
            'level': 3,
            'description': 'Use information in new situations',
            'keywords': ['apply', 'demonstrate', 'solve', 'use', 'implement',
                        'calculate', 'execute', 'show', 'illustrate', 'how'],
            'question_starters': [
                'How would you',
                'Apply',
                'Demonstrate',
                'Solve',
                'Calculate',
                'Show how'
            ],
            'marks_range': (3, 5)
        },
        'Analyze': {
            'level': 4,
            'description': 'Draw connections among ideas',
            'keywords': ['analyze', 'examine', 'compare', 'contrast', 'differentiate',
                        'distinguish', 'investigate', 'categorize', 'deduce'],
            'question_starters': [
                'Analyze',
                'Compare and contrast',
                'Examine',
                'Differentiate between',
                'What is the relationship',
                'Why is'
            ],
            'marks_range': (4, 7)
        },
        'Evaluate': {
            'level': 5,
            'description': 'Justify a decision or course of action',
            'keywords': ['evaluate', 'assess', 'justify', 'critique', 'judge',
                        'argue', 'defend', 'support', 'recommend', 'prioritize'],
            'question_starters': [
                'Evaluate',
                'Assess',
                'Justify',
                'Critique',
                'Argue for or against',
                'Which is better',
                'Recommend'
            ],
            'marks_range': (5, 10)
        },
        'Create': {
            'level': 6,
            'description': 'Produce new or original work',
            'keywords': ['create', 'design', 'construct', 'develop', 'formulate',
                        'propose', 'invent', 'compose', 'generate', 'plan'],
            'question_starters': [
                'Design',
                'Create',
                'Develop',
                'Propose',
                'Formulate a plan',
                'Construct',
                'How would you create'
            ],
            'marks_range': (7, 10)
        }
    }
    
    def __init__(self):
        """Initialize the Bloom's Taxonomy Classifier"""
        self.levels = self.BLOOM_LEVELS
    
    def classify_question(self, question: str) -> Dict[str, any]:
        """
        Classifies a question into a Bloom's Taxonomy level.
        
        Args:
            question: The question text to classify
            
        Returns:
            Dictionary with 'level', 'confidence', and 'explanation'
        """
        question_lower = question.lower()
        
        # Score each level
        level_scores = {}
        
        for level_name, level_data in self.BLOOM_LEVELS.items():
            score = 0
            
            # Check for keywords
            for keyword in level_data['keywords']:
                if keyword in question_lower:
                    score += 2
            
            # Check for question starters
            for starter in level_data['question_starters']:
                if question_lower.startswith(starter.lower()):
                    score += 5
                elif starter.lower() in question_lower:
                    score += 3
            
            level_scores[level_name] = score
        
        # Get the level with highest score
        if max(level_scores.values()) == 0:
            # Default to Understand if no matches
            best_level = 'Understand'
            confidence = 0.5
        else:
            best_level = max(level_scores, key=level_scores.get)
            # Normalize confidence between 0 and 1
            total_score = sum(level_scores.values())
            confidence = level_scores[best_level] / total_score if total_score > 0 else 0.5
        
        return {
            'level': best_level,
            'level_number': self.BLOOM_LEVELS[best_level]['level'],
            'confidence': confidence,
            'description': self.BLOOM_LEVELS[best_level]['description']
        }
    
    def get_bloom_template(self, level: str, topic: str) -> str:
        """
        Generates a question template for a specific Bloom level.
        
        Args:
            level: Bloom's taxonomy level name
            topic: The topic/concept for the question
            
        Returns:
            Question template string
        """
        if level not in self.BLOOM_LEVELS:
            level = 'Understand'
        
        import random
        starter = random.choice(self.BLOOM_LEVELS[level]['question_starters'])
        
        templates = {
            'Remember': f"{starter} {topic}.",
            'Understand': f"{starter} {topic} and its significance.",
            'Apply': f"{starter} use {topic} to solve a practical problem.",
            'Analyze': f"{starter} the components and relationships in {topic}.",
            'Evaluate': f"{starter} the effectiveness of {topic} in achieving specific goals.",
            'Create': f"{starter} a novel solution using the principles of {topic}."
        }
        
        return templates.get(level, f"Explain {topic}.")
    
    def suggest_bloom_level(self, marks: int) -> str:
        """
        Suggests appropriate Bloom level based on marks allocation.
        
        Args:
            marks: Number of marks for the question
            
        Returns:
            Suggested Bloom level name
        """
        for level_name, level_data in self.BLOOM_LEVELS.items():
            min_marks, max_marks = level_data['marks_range']
            if min_marks <= marks <= max_marks:
                return level_name
        
        # Default fallback
        if marks <= 2:
            return 'Remember'
        elif marks <= 4:
            return 'Understand'
        elif marks <= 5:
            return 'Apply'
        elif marks <= 7:
            return 'Analyze'
        else:
            return 'Evaluate'
    
    def get_level_info(self, level: str) -> Dict:
        """
        Returns detailed information about a Bloom level.
        
        Args:
            level: Bloom level name
            
        Returns:
            Dictionary with level information
        """
        return self.BLOOM_LEVELS.get(level, self.BLOOM_LEVELS['Understand'])
    
    def get_all_levels(self) -> List[str]:
        """Returns list of all Bloom taxonomy level names"""
        return list(self.BLOOM_LEVELS.keys())
    
    def validate_bloom_question(self, question: str, expected_level: str) -> Dict[str, any]:
        """
        Validates if a question matches the expected Bloom level.
        
        Args:
            question: Question text
            expected_level: Expected Bloom level
            
        Returns:
            Dictionary with validation results
        """
        classified = self.classify_question(question)
        
        is_valid = classified['level'] == expected_level
        
        return {
            'is_valid': is_valid,
            'detected_level': classified['level'],
            'expected_level': expected_level,
            'confidence': classified['confidence'],
            'suggestion': f"Consider rephrasing to match {expected_level} level" if not is_valid else "Question aligns well with expected level"
        }
