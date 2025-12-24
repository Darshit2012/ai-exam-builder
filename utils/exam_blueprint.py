"""
Exam Blueprint Generator
========================

Creates comprehensive exam blueprints with specifications.
Provides exam planning and design utilities.

FEATURE: Intelligent exam blueprint generation
"""

from typing import Dict, List
import json


class ExamBlueprint:
    """
    Generates and manages exam blueprints.
    Helps in planning exam structure based on curriculum.
    """
    
    def __init__(self):
        """Initialize blueprint generator"""
        pass
    
    def create_blueprint(self,
                         exam_name: str,
                         total_marks: int,
                         duration_minutes: int,
                         question_specs: Dict) -> Dict:
        """
        Creates comprehensive exam blueprint.
        
        Args:
            exam_name: Name of exam
            total_marks: Total marks
            duration_minutes: Exam duration
            question_specs: Question specifications (mcq_count, short_count, etc.)
            
        Returns:
            Complete exam blueprint
        """
        blueprint = {
            'exam_name': exam_name,
            'total_marks': total_marks,
            'duration_minutes': duration_minutes,
            'marking_scheme': self._create_marking_scheme(question_specs),
            'difficulty_distribution': self._plan_difficulty(question_specs),
            'bloom_distribution': self._plan_bloom_levels(question_specs),
            'question_structure': question_specs,
            'instructions': self._generate_instructions(exam_name, total_marks, duration_minutes),
            'assessment_outcomes': self._define_outcomes(question_specs)
        }
        
        return blueprint
    
    def _create_marking_scheme(self, question_specs: Dict) -> Dict:
        """
        Creates detailed marking scheme.
        
        Args:
            question_specs: Question specifications
            
        Returns:
            Marking scheme dictionary
        """
        scheme = {
            'MCQ': {
                'count': question_specs.get('mcq_count', 0),
                'marks_per_question': question_specs.get('mcq_marks', 1),
                'total_marks': question_specs.get('mcq_count', 0) * question_specs.get('mcq_marks', 1),
                'percentage': 0
            },
            'Short Answer': {
                'count': question_specs.get('short_count', 0),
                'marks_per_question': question_specs.get('short_marks', 2),
                'total_marks': question_specs.get('short_count', 0) * question_specs.get('short_marks', 2),
                'percentage': 0
            },
            'Long Answer': {
                'count': question_specs.get('long_count', 0),
                'marks_per_question': question_specs.get('long_marks', 5),
                'total_marks': question_specs.get('long_count', 0) * question_specs.get('long_marks', 5),
                'percentage': 0
            }
        }
        
        # Calculate percentages
        total = sum(item['total_marks'] for item in scheme.values())
        if total > 0:
            for item in scheme.values():
                item['percentage'] = round((item['total_marks'] / total) * 100, 1)
        
        return scheme
    
    def _plan_difficulty(self, question_specs: Dict) -> Dict:
        """
        Plans difficulty distribution.
        
        Args:
            question_specs: Question specifications
            
        Returns:
            Difficulty distribution dictionary
        """
        total_questions = (question_specs.get('mcq_count', 0) + 
                          question_specs.get('short_count', 0) + 
                          question_specs.get('long_count', 0))
        
        if total_questions == 0:
            return {}
        
        easy_percent = question_specs.get('easy_percent', 30)
        medium_percent = question_specs.get('medium_percent', 50)
        hard_percent = question_specs.get('hard_percent', 20)
        
        return {
            'Easy': {
                'percentage': easy_percent,
                'target_count': int((easy_percent / 100) * total_questions),
                'description': 'Basic recall and simple comprehension'
            },
            'Medium': {
                'percentage': medium_percent,
                'target_count': int((medium_percent / 100) * total_questions),
                'description': 'Application and analysis'
            },
            'Hard': {
                'percentage': hard_percent,
                'target_count': int((hard_percent / 100) * total_questions),
                'description': 'Synthesis and evaluation'
            }
        }
    
    def _plan_bloom_levels(self, question_specs: Dict) -> Dict:
        """
        Plans Bloom's Taxonomy distribution.
        
        Args:
            question_specs: Question specifications
            
        Returns:
            Bloom distribution dictionary
        """
        # Use user-provided bloom percentages if available
        user_bloom = question_specs.get('bloom_percentages', {})
        default_bloom = {
            'Remember': 10,
            'Understand': 20,
            'Apply': 25,
            'Analyze': 25,
            'Evaluate': 15,
            'Create': 5,
        }

        def pct(level: str) -> int:
            return user_bloom.get(level, default_bloom[level])

        return {
            'Remember': {
                'level': 1,
                'description': 'Recall facts and definitions',
                'percentage': pct('Remember'),
                'action_words': ['Define', 'List', 'State', 'Recall']
            },
            'Understand': {
                'level': 2,
                'description': 'Explain concepts and ideas',
                'percentage': pct('Understand'),
                'action_words': ['Explain', 'Summarize', 'Classify', 'Describe']
            },
            'Apply': {
                'level': 3,
                'description': 'Use information in new situations',
                'percentage': pct('Apply'),
                'action_words': ['Apply', 'Demonstrate', 'Show', 'Solve']
            },
            'Analyze': {
                'level': 4,
                'description': 'Draw connections between ideas',
                'percentage': pct('Analyze'),
                'action_words': ['Analyze', 'Compare', 'Contrast', 'Distinguish']
            },
            'Evaluate': {
                'level': 5,
                'description': 'Justify a decision or choice',
                'percentage': pct('Evaluate'),
                'action_words': ['Evaluate', 'Justify', 'Assess', 'Critique']
            },
            'Create': {
                'level': 6,
                'description': 'Produce new or original work',
                'percentage': pct('Create'),
                'action_words': ['Create', 'Design', 'Construct', 'Develop']
            }
        }
    
    def _generate_instructions(self, exam_name: str, total_marks: int, duration: int) -> Dict:
        """
        Generates standard exam instructions.
        
        Args:
            exam_name: Exam name
            total_marks: Total marks
            duration: Duration in minutes
            
        Returns:
            Instructions dictionary
        """
        return {
            'general': [
                f"This is {exam_name}",
                f"Total Marks: {total_marks}",
                f"Time Allowed: {duration} minutes",
                "All questions are compulsory",
                "Write neatly with clear handwriting"
            ],
            'mcq': [
                "For MCQs, select the most appropriate option",
                "Mark your answer clearly",
                "No negative marking for wrong answers"
            ],
            'short_answer': [
                "Answer in 2-5 sentences",
                "Write to the point",
                "Use appropriate technical terms"
            ],
            'long_answer': [
                "Answer in detailed paragraphs",
                "Structure your answer logically",
                "Support with examples and explanations"
            ]
        }
    
    def _define_outcomes(self, question_specs: Dict) -> List[str]:
        """
        Defines learning outcomes assessed by exam.
        
        Args:
            question_specs: Question specifications
            
        Returns:
            List of learning outcomes
        """
        outcomes = []
        
        if question_specs.get('mcq_count', 0) > 0:
            outcomes.append("Student can identify correct answers from given options")
        
        if question_specs.get('short_count', 0) > 0:
            outcomes.append("Student can explain concepts concisely")
        
        if question_specs.get('long_count', 0) > 0:
            outcomes.append("Student can provide comprehensive analysis and synthesis")
        
        outcomes.append("Student demonstrates mastery of course content")
        outcomes.append("Student can apply learned concepts to new situations")
        
        return outcomes
    
    def get_blueprint_summary(self, blueprint: Dict) -> str:
        """
        Gets readable blueprint summary.
        
        Args:
            blueprint: Exam blueprint
            
        Returns:
            Formatted summary string
        """
        time_per_mark = "N/A" if blueprint['total_marks'] == 0 else f"{blueprint['duration_minutes'] / blueprint['total_marks']:.1f}"
        summary = f"""
╔════════════════════════════════════════════════════════╗
║  EXAM BLUEPRINT: {blueprint['exam_name']}
╚════════════════════════════════════════════════════════╝

📋 BASIC INFORMATION:
   • Total Marks: {blueprint['total_marks']}
   • Duration: {blueprint['duration_minutes']} minutes
       • Time per Mark: {time_per_mark} minutes/mark

📊 MARKING SCHEME:
"""
        
        for q_type, scheme in blueprint['marking_scheme'].items():
            summary += f"""
   {q_type}:
      • Questions: {scheme['count']} × {scheme['marks_per_question']} marks
      • Total: {scheme['total_marks']} marks ({scheme['percentage']:.1f}%)
"""
        
        summary += f"""
📈 DIFFICULTY DISTRIBUTION:
"""
        
        for level, dist in blueprint['difficulty_distribution'].items():
            summary += f"\n   {level}: {dist['percentage']}% ({dist['target_count']} questions)"
            summary += f"\n      → {dist['description']}"
        
        summary += f"""

🧠 BLOOM'S TAXONOMY FOCUS:
"""
        
        for level, info in blueprint['bloom_distribution'].items():
            summary += f"\n   {level} (L{info['level']}): {info['percentage']}%"
            summary += f"\n      → {info['description']}"
        
        summary += "\n\n✅ This blueprint ensures balanced assessment across cognitive levels."
        
        return summary
