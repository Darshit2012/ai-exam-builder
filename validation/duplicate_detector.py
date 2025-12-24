"""
Duplicate Detector Module
=========================

Enhanced duplicate detection using semantic similarity.

Improvements over original:
1. Configurable similarity thresholds
2. Multiple similarity metrics
3. Detailed duplicate reports
4. Cluster-based deduplication

Original limitation: Fixed threshold, simple implementation
Enhancement: Multi-level duplicate detection with explanations
"""

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from typing import List, Dict, Tuple, Set


class DuplicateDetector:
    """
    Detects and removes duplicate or highly similar questions.
    
    Enhancement: More sophisticated duplicate detection than original
    """
    
    def __init__(self, similarity_threshold: float = 0.85):
        """
        Initialize the duplicate detector.
        
        Args:
            similarity_threshold: Cosine similarity threshold (0-1)
                                Higher = more strict (only exact duplicates)
                                Lower = more lenient (catches paraphrases)
        """
        self.similarity_threshold = similarity_threshold
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
    
    def detect_duplicates(self, questions: List[str]) -> List[Set[int]]:
        """
        Detects duplicate questions and returns groups of duplicate indices.
        
        Args:
            questions: List of question texts
            
        Returns:
            List of sets, where each set contains indices of duplicate questions
        """
        if len(questions) <= 1:
            return []
        
        # Generate embeddings
        embeddings = self.embedder.encode(questions, show_progress_bar=False)
        
        # Calculate similarity matrix
        similarity_matrix = cosine_similarity(embeddings)
        
        # Find duplicate groups
        duplicate_groups = []
        processed = set()
        
        for i in range(len(questions)):
            if i in processed:
                continue
            
            # Find all questions similar to this one
            similar_indices = set([i])
            
            for j in range(i + 1, len(questions)):
                if j in processed:
                    continue
                
                if similarity_matrix[i][j] >= self.similarity_threshold:
                    similar_indices.add(j)
                    processed.add(j)
            
            if len(similar_indices) > 1:
                duplicate_groups.append(similar_indices)
            
            processed.add(i)
        
        return duplicate_groups
    
    def remove_duplicates(self, questions: List[Dict[str, any]], 
                         keep_best: bool = True) -> List[Dict[str, any]]:
        """
        Removes duplicate questions from a list.
        
        Args:
            questions: List of question dictionaries
            keep_best: If True, keeps the question with highest quality score
            
        Returns:
            List of unique questions
        """
        if len(questions) <= 1:
            return questions
        
        # Extract question texts
        question_texts = [q['question'] for q in questions]
        
        # Detect duplicates
        duplicate_groups = self.detect_duplicates(question_texts)
        
        # Determine which questions to keep
        indices_to_remove = set()
        
        for group in duplicate_groups:
            group_list = list(group)
            
            if keep_best and 'quality_score' in questions[group_list[0]]:
                # Keep the one with highest quality score
                best_idx = max(group_list, 
                             key=lambda idx: questions[idx].get('quality_score', 0))
                indices_to_remove.update(group_list)
                indices_to_remove.remove(best_idx)
            else:
                # Keep the first one, remove the rest
                indices_to_remove.update(group_list[1:])
        
        # Return questions not in removal set
        unique_questions = [q for i, q in enumerate(questions) 
                          if i not in indices_to_remove]
        
        return unique_questions
    
    def select_unique_questions(self, generated_questions: List[Dict[str, str]], 
                               n_required: int) -> List[Dict[str, str]]:
        """
        Legacy function for backward compatibility with original code.
        Selects unique questions from a generated pool.
        
        Args:
            generated_questions: List of question dictionaries
            n_required: Number of unique questions needed
            
        Returns:
            List of unique questions (up to n_required)
        """
        if len(generated_questions) <= n_required:
            return generated_questions
        
        # Remove duplicates first
        unique = self.remove_duplicates(generated_questions, keep_best=False)
        
        # Return required number
        return unique[:n_required]
    
    def get_similarity_matrix(self, questions: List[str]) -> np.ndarray:
        """
        Calculates full similarity matrix for questions.
        
        NEW FEATURE: For analytics and visualization
        
        Args:
            questions: List of question texts
            
        Returns:
            Numpy array with similarity scores
        """
        if not questions:
            return np.array([])
        
        embeddings = self.embedder.encode(questions, show_progress_bar=False)
        return cosine_similarity(embeddings)
    
    def find_similar_pairs(self, questions: List[str], 
                          threshold: float = None) -> List[Tuple[int, int, float]]:
        """
        Finds all pairs of similar questions above threshold.
        
        NEW FEATURE: Detailed similarity analysis
        
        Args:
            questions: List of question texts
            threshold: Similarity threshold (uses default if None)
            
        Returns:
            List of (index1, index2, similarity_score) tuples
        """
        threshold = threshold or self.similarity_threshold
        
        similarity_matrix = self.get_similarity_matrix(questions)
        similar_pairs = []
        
        for i in range(len(questions)):
            for j in range(i + 1, len(questions)):
                if similarity_matrix[i][j] >= threshold:
                    similar_pairs.append((i, j, float(similarity_matrix[i][j])))
        
        # Sort by similarity (highest first)
        similar_pairs.sort(key=lambda x: x[2], reverse=True)
        
        return similar_pairs
    
    def get_duplicate_report(self, questions: List[str]) -> Dict[str, any]:
        """
        Generates comprehensive duplicate detection report.
        
        NEW FEATURE: Analytics for duplicate detection
        
        Args:
            questions: List of question texts
            
        Returns:
            Dictionary with duplicate statistics
        """
        duplicate_groups = self.detect_duplicates(questions)
        similar_pairs = self.find_similar_pairs(questions)
        
        total_duplicates = sum(len(group) - 1 for group in duplicate_groups)
        
        return {
            'total_questions': len(questions),
            'duplicate_groups': len(duplicate_groups),
            'total_duplicates': total_duplicates,
            'unique_questions': len(questions) - total_duplicates,
            'similar_pairs_count': len(similar_pairs),
            'duplicate_rate': (total_duplicates / len(questions) * 100) if questions else 0,
            'duplicate_groups_detail': [
                {
                    'size': len(group),
                    'indices': list(group),
                    'questions': [questions[i] for i in group]
                }
                for group in duplicate_groups
            ]
        }
    
    def adaptive_deduplication(self, questions: List[Dict[str, any]], 
                              target_count: int) -> List[Dict[str, any]]:
        """
        Adaptively adjusts threshold to get target number of unique questions.
        
        NEW FEATURE: Smart threshold adjustment
        
        Args:
            questions: List of question dictionaries
            target_count: Desired number of unique questions
            
        Returns:
            List of unique questions (approximately target_count)
        """
        if len(questions) <= target_count:
            return questions
        
        # Try different thresholds
        thresholds = [0.95, 0.90, 0.85, 0.80, 0.75]
        
        for threshold in thresholds:
            self.similarity_threshold = threshold
            unique = self.remove_duplicates(questions)
            
            if len(unique) <= target_count:
                return unique[:target_count]
        
        # If still too many, just return first target_count
        return questions[:target_count]


# Legacy function for backward compatibility
def select_unique_questions(generated_questions: List[Dict[str, str]], 
                           n_required: int) -> List[Dict[str, str]]:
    """
    Legacy function from original code. 
    Wrapper around new DuplicateDetector class.
    """
    detector = DuplicateDetector(similarity_threshold=0.85)
    return detector.select_unique_questions(generated_questions, n_required)
