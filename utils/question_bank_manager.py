"""
Question Bank Manager
=====================

Manages question bank creation, export, import, and retrieval.
Provides utilities for question archiving and analysis.

FEATURE: Complete question bank management system
"""

import json
import os
from typing import Dict, List
from datetime import datetime
import hashlib


class QuestionBankManager:
    """
    Manages question bank operations:
    - Save/load questions
    - Export/import in JSON format
    - Search and filter questions
    - Archive and versioning
    """
    
    def __init__(self, bank_file: str = "data/question_bank.json"):
        """
        Initialize question bank manager.
        
        Args:
            bank_file: Path to question bank JSON file
        """
        self.bank_file = bank_file
        self.bank = self._load_bank()
    
    def _load_bank(self) -> Dict:
        """Load question bank from file."""
        if os.path.exists(self.bank_file):
            try:
                with open(self.bank_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return {'questions': [], 'metadata': {}}
        return {'questions': [], 'metadata': {}}
    
    def _save_bank(self):
        """Save question bank to file."""
        os.makedirs(os.path.dirname(self.bank_file) or '.', exist_ok=True)
        with open(self.bank_file, 'w', encoding='utf-8') as f:
            json.dump(self.bank, f, indent=2, ensure_ascii=False)
    
    def add_questions(self, questions: List[Dict], exam_name: str = "") -> Dict:
        """
        Add questions to bank.
        
        Args:
            questions: List of question dictionaries
            exam_name: Optional exam name for grouping
            
        Returns:
            Status dictionary with counts
        """
        added_count = 0
        duplicate_count = 0
        
        for question in questions:
            # Generate unique ID
            q_hash = self._generate_question_hash(question)
            
            # Check if exists
            if any(q.get('id') == q_hash for q in self.bank.get('questions', [])):
                duplicate_count += 1
                continue
            
            # Add metadata
            question['id'] = q_hash
            question['added_date'] = datetime.now().isoformat()
            question['exam_source'] = exam_name
            
            self.bank['questions'].append(question)
            added_count += 1
        
        # Update metadata
        self.bank['metadata']['total_questions'] = len(self.bank['questions'])
        self.bank['metadata']['last_updated'] = datetime.now().isoformat()
        
        self._save_bank()
        
        return {
            'added': added_count,
            'duplicates': duplicate_count,
            'total': len(self.bank['questions'])
        }
    
    def search_questions(self, 
                        query: str = "",
                        difficulty: str = None,
                        bloom_level: str = None,
                        topic: str = None,
                        question_type: str = None) -> List[Dict]:
        """
        Search questions with filters.
        
        Args:
            query: Text search query
            difficulty: Filter by difficulty
            bloom_level: Filter by Bloom level
            topic: Filter by topic
            question_type: Filter by question type
            
        Returns:
            List of matching questions
        """
        results = self.bank.get('questions', [])
        
        # Text search
        if query:
            query_lower = query.lower()
            results = [q for q in results if 
                      query_lower in q.get('question', '').lower() or
                      query_lower in q.get('topic', '').lower()]
        
        # Filter by difficulty
        if difficulty:
            results = [q for q in results if q.get('difficulty') == difficulty]
        
        # Filter by Bloom level
        if bloom_level:
            results = [q for q in results if q.get('bloom_level') == bloom_level]
        
        # Filter by topic
        if topic:
            results = [q for q in results if q.get('topic') == topic]
        
        # Filter by question type
        if question_type:
            results = [q for q in results if q.get('question_type') == question_type]
        
        return results
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about question bank.
        
        Returns:
            Statistics dictionary
        """
        questions = self.bank.get('questions', [])
        
        if not questions:
            return {'total': 0}
        
        # Count by difficulty
        difficulty_count = {}
        for q in questions:
            diff = q.get('difficulty', 'Unknown')
            difficulty_count[diff] = difficulty_count.get(diff, 0) + 1
        
        # Count by Bloom level
        bloom_count = {}
        for q in questions:
            bloom = q.get('bloom_level', 'Unknown')
            bloom_count[bloom] = bloom_count.get(bloom, 0) + 1
        
        # Count by topic
        topic_count = {}
        for q in questions:
            topic = q.get('topic', 'Unknown')
            topic_count[topic] = topic_count.get(topic, 0) + 1
        
        # Count by type
        type_count = {}
        for q in questions:
            q_type = q.get('question_type', 'Unknown')
            type_count[q_type] = type_count.get(q_type, 0) + 1
        
        return {
            'total': len(questions),
            'by_difficulty': difficulty_count,
            'by_bloom_level': bloom_count,
            'by_topic': topic_count,
            'by_type': type_count,
            'last_updated': self.bank.get('metadata', {}).get('last_updated')
        }
    
    def export_questions(self, questions: List[Dict], filename: str) -> bool:
        """
        Export questions to JSON file.
        
        Args:
            questions: Questions to export
            filename: Export filename
            
        Returns:
            Success boolean
        """
        try:
            export_data = {
                'export_date': datetime.now().isoformat(),
                'total_questions': len(questions),
                'questions': questions
            }
            
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            
            return True
        except Exception as e:
            print(f"Export failed: {str(e)}")
            return False
    
    def import_questions(self, filename: str) -> Dict:
        """
        Import questions from JSON file.
        
        Args:
            filename: Import filename
            
        Returns:
            Status dictionary
        """
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            questions = data.get('questions', [])
            return self.add_questions(questions, f"imported_{filename}")
        except Exception as e:
            print(f"Import failed: {str(e)}")
            return {'added': 0, 'duplicates': 0, 'error': str(e)}
    
    def _generate_question_hash(self, question: Dict) -> str:
        """
        Generate unique hash for question.
        
        Args:
            question: Question dictionary
            
        Returns:
            Hash string
        """
        q_text = question.get('question', '')
        a_text = question.get('answer', '')
        combined = f"{q_text}:{a_text}"
        return hashlib.md5(combined.encode()).hexdigest()[:12]
    
    def get_all_topics(self) -> List[str]:
        """Get all unique topics in bank."""
        topics = set()
        for q in self.bank.get('questions', []):
            topic = q.get('topic')
            if topic:
                topics.add(topic)
        return sorted(list(topics))
    
    def get_all_difficulties(self) -> List[str]:
        """Get all unique difficulties in bank."""
        difficulties = set()
        for q in self.bank.get('questions', []):
            difficulty = q.get('difficulty')
            if difficulty:
                difficulties.add(difficulty)
        return sorted(list(difficulties))
    
    def get_all_bloom_levels(self) -> List[str]:
        """Get all unique Bloom levels in bank."""
        levels = set()
        for q in self.bank.get('questions', []):
            level = q.get('bloom_level')
            if level:
                levels.add(level)
        return sorted(list(levels))
