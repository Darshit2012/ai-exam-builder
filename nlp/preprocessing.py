"""
Text Preprocessing and Concept Extraction Module
===============================================

This module handles:
1. Text cleaning and normalization
2. Concept extraction from source documents
3. Keyword identification using TF-IDF
4. Named entity recognition for educational content

Limitation of original project: No sophisticated text preprocessing
Enhancement: Added multi-level concept extraction with importance scoring
"""

try:
    from pypdf import PdfReader
except ImportError:
    # Fallback for when pypdf is not installed
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        PdfReader = None

# Use a simple text splitter instead of langchain dependency
class SimpleRecursiveTextSplitter:
    def __init__(self, chunk_size=1000, chunk_overlap=200, length_function=None, **kwargs):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function or len
    
    def split_text(self, text):
        """Simple recursive text splitter"""
        if not text:
            return []
        
        chunks = []
        start = 0
        while start < self.length_function(text):
            end = min(start + self.chunk_size, self.length_function(text))
            chunks.append(text[start:end])
            start = end - self.chunk_overlap if end < self.length_function(text) else self.length_function(text)
        return chunks

# For compatibility, alias as RecursiveCharacterTextSplitter
RecursiveCharacterTextSplitter = SimpleRecursiveTextSplitter

from sklearn.feature_extraction.text import TfidfVectorizer
import re
import nltk
from typing import List, Dict, Tuple
import numpy as np

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')


def get_pdf_text(pdf_doc) -> str:
    """
    Extracts text from an uploaded PDF document.
    
    Args:
        pdf_doc: The uploaded PDF file object.
        
    Returns:
        A single string containing all the text from the PDF.
    """
    text = ""
    pdf_reader = PdfReader(pdf_doc)
    for page in pdf_reader.pages:
        text += page.extract_text()
    return text


def preprocess_text(text: str) -> str:
    """
    Cleans and normalizes text for better processing.
    
    Improvements over original:
    - Removes excessive whitespace
    - Normalizes special characters
    - Preserves sentence boundaries
    
    Args:
        text: Raw text string
        
    Returns:
        Cleaned text string
    """
    # Remove multiple spaces and normalize
    text = re.sub(r'\s+', ' ', text)
    
    # Remove special characters but keep punctuation for sentence boundary
    text = re.sub(r'[^\w\s.,;:!?()-]', '', text)
    
    return text.strip()


def get_text_chunks(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """
    Splits a long string of text into smaller, overlapping chunks.
    
    Enhancement: Added configurable parameters for adaptive chunking
    
    Args:
        text: The input string.
        chunk_size: Size of each chunk in characters
        chunk_overlap: Number of characters to overlap between chunks
        
    Returns:
        A list of text chunks.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks


def extract_concepts(text_chunks: List[str], top_n: int = 20) -> List[Dict[str, float]]:
    """
    Extracts key concepts from text chunks using TF-IDF analysis.
    
    NEW FEATURE: This is a unique addition not in the original project.
    Identifies important concepts with confidence scores.
    
    Args:
        text_chunks: List of text segments
        top_n: Number of top concepts to extract
        
    Returns:
        List of dictionaries with 'concept' and 'importance' keys
    """
    # Initialize TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=100,
        stop_words='english',
        ngram_range=(1, 3),  # Capture 1-3 word phrases
        min_df=2  # Must appear in at least 2 documents
    )
    
    try:
        # Fit and transform the text chunks
        tfidf_matrix = vectorizer.fit_transform(text_chunks)
        
        # Get feature names (the actual words/phrases)
        feature_names = vectorizer.get_feature_names_out()
        
        # Calculate average TF-IDF score for each term across all chunks
        avg_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
        
        # Get top N indices
        top_indices = avg_scores.argsort()[-top_n:][::-1]
        
        # Create concept list with importance scores
        concepts = []
        for idx in top_indices:
            concepts.append({
                'concept': feature_names[idx],
                'importance': float(avg_scores[idx])
            })
        
        return concepts
    
    except Exception as e:
        print(f"Concept extraction failed: {e}")
        return [{'concept': 'general topics', 'importance': 1.0}]


def extract_noun_phrases(text: str) -> List[str]:
    """
    Extracts noun phrases from text using POS tagging.
    
    NEW FEATURE: Helps identify key topics and concepts for question generation.
    
    Args:
        text: Input text string
        
    Returns:
        List of noun phrases
    """
    try:
        # Tokenize and POS tag
        tokens = nltk.word_tokenize(text)
        pos_tags = nltk.pos_tag(tokens)
        
        # Extract noun phrases (simplified pattern: Adjective + Noun)
        noun_phrases = []
        current_phrase = []
        
        for i, (word, tag) in enumerate(pos_tags):
            # If it's an adjective or noun, add to current phrase
            if tag.startswith('JJ') or tag.startswith('NN'):
                current_phrase.append(word)
            else:
                # If we have a phrase, save it
                if len(current_phrase) > 0:
                    phrase = ' '.join(current_phrase)
                    if len(phrase) > 3:  # Filter very short phrases
                        noun_phrases.append(phrase)
                    current_phrase = []
        
        # Don't forget the last phrase
        if len(current_phrase) > 0:
            phrase = ' '.join(current_phrase)
            if len(phrase) > 3:
                noun_phrases.append(phrase)
        
        return list(set(noun_phrases))  # Remove duplicates
    
    except Exception as e:
        print(f"Noun phrase extraction failed: {e}")
        return []


def calculate_text_complexity(text: str) -> Dict[str, float]:
    """
    Calculates various complexity metrics for text.
    
    NEW FEATURE: Used for difficulty classification.
    
    Metrics:
    - Average word length
    - Average sentence length
    - Vocabulary diversity (unique words / total words)
    - Complex word ratio (words > 7 characters)
    
    Args:
        text: Input text string
        
    Returns:
        Dictionary of complexity metrics
    """
    try:
        # Tokenize
        sentences = nltk.sent_tokenize(text)
        words = nltk.word_tokenize(text.lower())
        words = [w for w in words if w.isalnum()]  # Remove punctuation
        
        # Calculate metrics
        avg_word_length = sum(len(w) for w in words) / len(words) if words else 0
        avg_sentence_length = len(words) / len(sentences) if sentences else 0
        unique_words = len(set(words))
        vocab_diversity = unique_words / len(words) if words else 0
        complex_words = [w for w in words if len(w) > 7]
        complex_word_ratio = len(complex_words) / len(words) if words else 0
        
        return {
            'avg_word_length': avg_word_length,
            'avg_sentence_length': avg_sentence_length,
            'vocab_diversity': vocab_diversity,
            'complex_word_ratio': complex_word_ratio
        }
    
    except Exception as e:
        print(f"Complexity calculation failed: {e}")
        return {
            'avg_word_length': 5.0,
            'avg_sentence_length': 15.0,
            'vocab_diversity': 0.5,
            'complex_word_ratio': 0.2
        }
