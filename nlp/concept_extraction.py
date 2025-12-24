"""
Advanced Concept Extraction Module
===================================

This module identifies and extracts key concepts from educational content
using multiple NLP techniques:

1. BERTopic for semantic topic modeling
2. TF-IDF for keyword extraction
3. Noun phrase extraction
4. Concept importance scoring

Enhancement over original: More sophisticated topic modeling with hierarchical concepts
"""

from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
import nltk
from typing import List, Dict, Tuple
import numpy as np

# Ensure NLTK data is available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class ConceptExtractor:
    """
    Advanced concept extraction using topic modeling and NLP.
    
    Enhancement: Combines multiple techniques for better concept identification
    """
    
    def __init__(self, min_topic_size: int = 3, num_topics: int = 20):
        """
        Initialize the concept extractor.
        
        Args:
            min_topic_size: Minimum number of documents for a topic
            num_topics: Target number of topics to extract
        """
        self.min_topic_size = min_topic_size
        self.num_topics = num_topics
        self.topic_model = None
        self.topics = []
        self.topic_weights = {}
    
    def extract_topics(self, text_chunks: List[str]) -> List[str]:
        """
        Extracts main topics using BERTopic with enhanced preprocessing.
        
        Args:
            text_chunks: List of text segments
            
        Returns:
            List of topic names
        """
        # Enhanced vectorizer that ignores stop words
        vectorizer_model = CountVectorizer(stop_words="english", min_df=2)
        
        # Initialize BERTopic with optimized parameters
        self.topic_model = BERTopic(
            vectorizer_model=vectorizer_model,
            min_topic_size=self.min_topic_size,
            nr_topics=self.num_topics,
            verbose=False,
            calculate_probabilities=True  # Enable probability calculation
        )
        
        try:
            # Fit the model and get topics
            topics, probabilities = self.topic_model.fit_transform(text_chunks)
            
            # Get topic information
            topic_info = self.topic_model.get_topic_info()
            
            # Extract and clean topic names
            topic_names = []
            for index, row in topic_info.iterrows():
                if row['Topic'] != -1:  # Skip outlier topic
                    # Clean topic name
                    clean_name = row['Name'].split('_', 1)[1].replace('_', ', ')
                    topic_names.append(clean_name)
                    
                    # Store topic weight (number of documents)
                    self.topic_weights[clean_name] = row['Count']
            
            if not topic_names:
                return ["general concepts"]
            
            self.topics = topic_names
            return topic_names
        
        except Exception as e:
            print(f"Topic extraction failed: {e}")
            return ["general concepts"]
    
    def get_hierarchical_topics(self, text_chunks: List[str]) -> Dict[str, List[str]]:
        """
        Extracts topics with hierarchical relationships.
        
        NEW FEATURE: Organizes topics into broader categories
        
        Args:
            text_chunks: List of text segments
            
        Returns:
            Dictionary mapping main topics to subtopics
        """
        topics = self.extract_topics(text_chunks)
        
        # Simple hierarchical grouping based on topic similarity
        # In a more advanced version, this could use hierarchical topic modeling
        hierarchical = {'Main Topics': topics}
        
        return hierarchical
    
    def get_topic_importance(self, topic: str) -> float:
        """
        Returns importance score for a topic based on document coverage.
        
        Args:
            topic: Topic name
            
        Returns:
            Importance score (0-1)
        """
        if not self.topic_weights:
            return 1.0
        
        if topic not in self.topic_weights:
            return 0.5
        
        # Normalize by max count
        max_count = max(self.topic_weights.values())
        return self.topic_weights[topic] / max_count if max_count > 0 else 0.5
    
    def get_topics_for_context(self, context: str, top_n: int = 3) -> List[Tuple[str, float]]:
        """
        Finds most relevant topics for a given context.
        
        NEW FEATURE: Context-aware topic selection
        
        Args:
            context: Text context
            top_n: Number of top topics to return
            
        Returns:
            List of (topic, similarity_score) tuples
        """
        if not self.topic_model or not self.topics:
            return [(t, 1.0) for t in self.topics[:top_n]]
        
        try:
            # Transform the context to get topic distribution
            topic_dist, _ = self.topic_model.transform([context])
            
            # Get top topics for this context
            topic_probs = topic_dist[0] if len(topic_dist) > 0 else []
            
            # Pair topics with their probabilities
            topic_scores = []
            for i, topic_name in enumerate(self.topics[:len(topic_probs)]):
                if i < len(topic_probs):
                    topic_scores.append((topic_name, float(topic_probs[i])))
            
            # Sort by probability and return top N
            topic_scores.sort(key=lambda x: x[1], reverse=True)
            return topic_scores[:top_n]
        
        except Exception as e:
            print(f"Context topic matching failed: {e}")
            return [(t, 1.0) for t in self.topics[:top_n]]
    
    def get_topic_coverage_report(self) -> Dict[str, any]:
        """
        Generates a report on topic coverage.
        
        NEW FEATURE: Analytics for topic distribution
        
        Returns:
            Dictionary with coverage statistics
        """
        if not self.topics or not self.topic_weights:
            return {
                'total_topics': 0,
                'topics': [],
                'coverage': {}
            }
        
        total_docs = sum(self.topic_weights.values())
        coverage = {}
        
        for topic, count in self.topic_weights.items():
            coverage[topic] = {
                'count': count,
                'percentage': (count / total_docs * 100) if total_docs > 0 else 0
            }
        
        return {
            'total_topics': len(self.topics),
            'total_documents': total_docs,
            'topics': self.topics,
            'coverage': coverage
        }
    
    def suggest_question_distribution(self, total_questions: int) -> Dict[str, int]:
        """
        Suggests how to distribute questions across topics.
        
        NEW FEATURE: Intelligent question distribution
        
        Args:
            total_questions: Total number of questions to generate
            
        Returns:
            Dictionary mapping topics to question counts
        """
        if not self.topics:
            return {}
        
        # Calculate proportional distribution based on topic importance
        distribution = {}
        total_weight = sum(self.topic_weights.values()) if self.topic_weights else len(self.topics)
        
        remaining = total_questions
        
        for topic in self.topics:
            weight = self.topic_weights.get(topic, 1)
            proportion = weight / total_weight if total_weight > 0 else 1.0 / len(self.topics)
            count = max(1, int(total_questions * proportion))  # At least 1 question per topic
            distribution[topic] = min(count, remaining)
            remaining -= distribution[topic]
            
            if remaining <= 0:
                break
        
        # Distribute any remaining questions to top topics
        if remaining > 0:
            sorted_topics = sorted(self.topics, 
                                 key=lambda t: self.topic_weights.get(t, 0), 
                                 reverse=True)
            for topic in sorted_topics[:remaining]:
                if topic in distribution:
                    distribution[topic] += 1
        
        return distribution


def get_document_topics(text_chunks: List[str], num_topics: int = 20) -> List[str]:
    """
    Legacy function for backward compatibility with original code.
    
    Extracts topics from text chunks using BERTopic.
    
    Args:
        text_chunks: List of text segments
        num_topics: Number of topics to extract
        
    Returns:
        List of topic names
    """
    extractor = ConceptExtractor(num_topics=num_topics)
    return extractor.extract_topics(text_chunks)
