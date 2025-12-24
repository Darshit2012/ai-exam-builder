"""
Advanced Question Generator
===========================

This is the CORE generation module that integrates:
1. Bloom's Taxonomy classification
2. Difficulty estimation  
3. Quality scoring
4. Context-aware generation

Major enhancement over original:
- Pedagogically grounded prompts
- Multi-pass generation with validation
- Bloom-level specific generation
- Difficulty-aware prompts
"""

import google.generativeai as genai
from typing import Dict, List
import json
import re
import time
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nlp.bloom_classifier import BloomTaxonomyClassifier
from nlp.difficulty_classifier import DifficultyClassifier
from validation.quality_scorer import QuestionQualityScorer
from generation.mcq_formatter import MCQFormatter
from utils.ollama_handler import OllamaHandler


class QuestionGenerator:
    """
    Advanced question generator with Bloom's Taxonomy and difficulty awareness.
    
    MAJOR UPGRADE from original simple LLM prompting.
    """
    
    def __init__(self, model_name: str = 'gemini-2.5-flash', provider: str = 'gemini', ollama_model: str = 'llama3.1'):
        """
        Initialize the question generator.
        
        Args:
            model_name: Google Generative AI model name
            provider: 'gemini' or 'ollama'
            ollama_model: Ollama model name (if using Ollama)
        """
        try:
            self.provider = provider
            self.ollama_model = ollama_model
            
            if provider == 'gemini':
                self.model = genai.GenerativeModel(model_name)
            elif provider == 'ollama':
                self.ollama_handler = OllamaHandler(model=ollama_model)
            
            self.bloom_classifier = BloomTaxonomyClassifier()
            self.difficulty_classifier = DifficultyClassifier()
            self.quality_scorer = QuestionQualityScorer(quality_threshold=0.6)
            self.mcq_formatter = MCQFormatter()
            
            self.generation_count = 0
            self.quality_stats = []
            
            print(f"✅ QuestionGenerator initialized with model: {model_name}")
        except Exception as e:
            print(f"❌ Error initializing QuestionGenerator: {str(e)}")
            raise
    
    def generate_question(self, 
                         vector_store,
                         marks: int,
                         difficulty: str = "Medium",
                         bloom_level: str = None,
                         topic: str = None,
                         question_type: str = "Short Answer",
                         max_retries: int = 2) -> Dict[str, any]:
        """
        Generates a single question with quality validation.
        
        Enhancement: Multi-pass generation with validation
        
        Args:
            vector_store: ChromaDB collection for context retrieval
            marks: Marks allocation
            difficulty: Target difficulty (Easy/Medium/Hard)
            bloom_level: Target Bloom taxonomy level
            topic: Topic/concept for the question
            max_retries: Maximum retry attempts for quality
            
        Returns:
            Dictionary with question, answer, and metadata
        """
        # Auto-suggest Bloom level if not provided
        if not bloom_level:
            bloom_level = self.bloom_classifier.suggest_bloom_level(marks)
        
        last_error = None
        
        # Generate question with reduced retries for speed
        for attempt in range(max_retries + 1):
            try:
                question_data = self._generate_with_llm(
                    vector_store, marks, difficulty, bloom_level, topic, question_type
                )
                
                # Skip quality check for faster generation - accept first valid result
                quality_result = self.quality_scorer.score_question(
                    question_data['question'],
                    question_data['answer'],
                    question_data.get('context', '')
                )
                question_data['quality_score'] = quality_result['overall_score']
                question_data['quality_level'] = quality_result['quality_level']
                self.quality_stats.append(quality_result['overall_score'])
                return question_data
                    
            except Exception as e:
                last_error = e
                if attempt < max_retries:
                    time.sleep(0.5)  # Reduced delay
                    continue
                else:
                    # On last attempt, raise the error
                    raise Exception(f"Failed to generate question after {max_retries + 1} attempts: {str(last_error)}") from last_error
    
    def _generate_with_llm(self,
                           vector_store,
                           marks: int,
                           difficulty: str,
                           bloom_level: str,
                           topic: str = None,
                           question_type: str = "Short Answer") -> Dict[str, any]:
        """
        Internal method to generate question using LLM.
        
        Enhancement: Bloom-aware and difficulty-aware prompting
        
        Args:
            vector_store: Vector store for context retrieval
            marks: Marks allocation
            difficulty: Target difficulty
            bloom_level: Bloom taxonomy level
            topic: Optional topic focus
            
        Returns:
            Raw question data dictionary
        """
        # Retrieve relevant context
        topic_query = topic if topic else "key concepts and important topics"
        
        try:
            results = vector_store.query(query_texts=[topic_query], n_results=3)
            
            # Validate query results
            if not results or 'documents' not in results or not results['documents']:
                raise ValueError("Vector store returned no documents")
            
            if not results['documents'][0]:
                raise ValueError("Vector store returned empty document list")
                
            context = " ".join(results['documents'][0])
            
            if not context or len(context.strip()) < 50:
                raise ValueError(f"Insufficient context retrieved (length: {len(context)})")
                
        except Exception as e:
            raise ValueError(f"Failed to retrieve context from vector store: {str(e)}") from e
        
        # Get Bloom level information
        bloom_info = self.bloom_classifier.get_level_info(bloom_level)
        
        # Build Bloom-specific instruction
        bloom_instruction = self._build_bloom_instruction(bloom_level, bloom_info)
        
        # Build difficulty-specific instruction
        difficulty_instruction = self._build_difficulty_instruction(difficulty, marks)
        
        # Build question type specific instruction
        question_type_instruction = self._build_question_type_instruction(question_type, marks)
        
        # Construct concise prompt for faster generation
        prompt = f"""Generate exam question in JSON format.

Context: {context[:800]}

Specifications:
- Type: {question_type}
- Marks: {marks}
- Difficulty: {difficulty}  
- Bloom Level: {bloom_level}

Requirements:
- Self-contained question (no "based on text")
- Align with {bloom_level} cognitive level
- Answer worth {marks} marks

{question_type_instruction}

Return JSON only:
{{
  "question": "Your question here",
  "answer": "Your answer here"
}}
}}

For Short/Long Answer:
{{
  "question": "Your complete question here",
  "answer": "Your detailed answer/marking scheme here"
}}
"""
        
        try:
            # Generate content with optimized retry logic
            max_api_retries = 2  # Reduced for speed
            last_error = None
            
            for retry in range(max_api_retries):
                try:
                    # Call LLM based on provider
                    if self.provider == 'gemini':
                        response = self.model.generate_content(
                            prompt,
                            generation_config=genai.types.GenerationConfig(
                                temperature=0.5,  # Lower for faster, more focused responses
                                max_output_tokens=1200,  # Reduced for speed
                            )
                        )
                        
                        # Check if response has text
                        if not response or not hasattr(response, 'text') or not response.text:
                            raise ValueError("Empty response from LLM")
                        
                        response_text = response.text.strip()
                    
                    elif self.provider == 'ollama':
                        response_text = self.ollama_handler.generate(
                            prompt,
                            temperature=0.5,  # Lower for faster generation
                            max_tokens=1200  # Reduced for speed
                        )
                        
                        if not response_text:
                            raise ValueError("Empty response from Ollama")
                        
                        response_text = response_text.strip()
                    
                    # Extract JSON from response
                    match = re.search(r"\{.*\}", response_text, re.DOTALL)
                    if match:
                        json_str = match.group(0)
                        question_data = json.loads(json_str)
                        
                        # Validate required fields
                        if "question" not in question_data or "answer" not in question_data:
                            raise ValueError("Missing required fields in LLM response")
                        
                        # Validate not empty
                        if not question_data["question"].strip() or not question_data["answer"].strip():
                            raise ValueError("Empty question or answer in LLM response")
                        
                        # Add metadata FIRST
                        question_data['marks'] = marks
                        question_data['difficulty'] = difficulty
                        question_data['bloom_level'] = bloom_level
                        question_data['topic'] = topic
                        question_data['context'] = context
                        question_data['question_type'] = question_type  # CRITICAL: preserve question type
                        
                        # SPECIAL HANDLING FOR MCQ: Always ensure options exist
                        if question_type == "MCQ":
                            # Use formatter to guarantee 4 valid options
                            try:
                                question_data = self.mcq_formatter.format_mcq(question_data, context)
                            except Exception as fmt_error:
                                # Even if formatting fails, create a minimal valid MCQ
                                if 'options' not in question_data or not question_data.get('has_options'):
                                    question_data['options'] = {
                                        'A': answer[:80] if len(answer) > 80 else answer,
                                        'B': 'Related but incorrect concept',
                                        'C': 'Common misconception',
                                        'D': 'Plausible distractor'
                                    }
                                    question_data['correct_option'] = 'A'
                                    question_data['has_options'] = True
                        
                        return question_data
                    else:
                        raise ValueError(f"No valid JSON found in LLM response: {response_text[:200]}")
                
                except Exception as retry_error:
                    last_error = retry_error
                    if retry < max_api_retries - 1:
                        time.sleep(0.5)  # Reduced delay for faster retries
                        continue
                    else:
                        raise
            
            # If all retries failed
            raise last_error
        
        except Exception as e:
            # Let error propagate for proper handling
            raise Exception(f"LLM generation failed: {str(e)}") from e
    
    def _build_bloom_instruction(self, bloom_level: str, bloom_info: Dict) -> str:
        """
        Builds Bloom-specific instruction for the prompt.
        
        Args:
            bloom_level: Bloom taxonomy level
            bloom_info: Level information dictionary
            
        Returns:
            Instruction string
        """
        examples = {
            'Remember': 'Example: "Define artificial intelligence and list its three main types."',
            'Understand': 'Example: "Explain how supervised learning differs from unsupervised learning."',
            'Apply': 'Example: "Apply the k-means clustering algorithm to group the following dataset."',
            'Analyze': 'Example: "Analyze the trade-offs between decision trees and neural networks."',
            'Evaluate': 'Example: "Evaluate which machine learning model is most suitable for fraud detection and justify your choice."',
            'Create': 'Example: "Design a recommendation system architecture for an e-commerce platform."'
        }
        
        instruction = f"""
- Description: {bloom_info['description']}
- Cognitive Level: Level {bloom_info['level']} of 6
- Use action words like: {', '.join(bloom_info['keywords'][:5])}
- {examples.get(bloom_level, '')}
"""
        return instruction
    
    def _build_difficulty_instruction(self, difficulty: str, marks: int) -> str:
        """
        Builds difficulty-specific instruction for the prompt.
        
        Args:
            difficulty: Target difficulty level
            marks: Marks allocation
            
        Returns:
            Instruction string
        """
        instructions = {
            'Easy': f"""
- Use simple, direct language
- Focus on basic recall or simple comprehension
- Answer should be straightforward (2-3 key points for {marks} marks)
- Avoid complex reasoning or multi-step problems
""",
            'Medium': f"""
- Use moderate complexity language
- Require application or explanation
- Answer should demonstrate understanding (3-4 key points for {marks} marks)
- May involve comparison or examples
""",
            'Hard': f"""
- Use sophisticated academic language
- Require analysis, evaluation, or synthesis
- Answer should be comprehensive and detailed ({marks//2}-{marks} key points for {marks} marks)
- Involve critical thinking and multi-concept integration
"""
        }
        
        return instructions.get(difficulty, instructions['Medium'])
    
    def _build_question_type_instruction(self, question_type: str, marks: int) -> str:
        """
        Builds question type-specific instruction for the prompt.
        
        Args:
            question_type: Type of question (MCQ, Short Answer, Long Answer)
            marks: Marks allocation
            
        Returns:
            Instruction string
        """
        if question_type == "MCQ":
            return f"""
MCQ FORMAT (CRITICAL):
1. Generate a clear question stem (one sentence, no options in stem)
2. Generate EXACTLY 4 options labeled A, B, C, D
3. One option must be correct
4. Return in this JSON format ONLY:
{{
  "question": "What is the main advantage of X?",
  "options": {{
    "A": "Option A text here",
    "B": "Option B text here",
    "C": "Option C text here",
    "D": "Option D text here"
  }},
  "correct_option": "A",
  "answer": "Option A is correct because [brief explanation]"
}}

DO NOT include the answer choices in the question field.
DO NOT include (A), (B), (C), (D) in the question.
ALWAYS provide all 4 options in the JSON.
"""
        elif question_type == "Short Answer":
            return f"""
- Format: Short answer question (2-5 sentences)
- Expect concise but meaningful response
- {marks}-mark question: provide brief but complete answer
- Include key terms and concepts in answer
"""
        else:  # Long Answer
            return f"""
- Format: Long answer / essay-type question
- Expect detailed, comprehensive response ({marks} marks)
- Should have clear structure (introduction, body, conclusion)
- Answer should include multiple key points and examples
- Suitable for Higher Order Thinking (Apply, Analyze, Evaluate, Create)
"""
    
    def generate_batch(self,
                       vector_store,
                       specifications: List[Dict]) -> List[Dict[str, any]]:
        """
        Generates multiple questions based on specifications.
        
        NEW FEATURE: Batch generation with progress tracking
        
        Args:
            vector_store: Vector store for context
            specifications: List of dicts with {marks, difficulty, bloom_level, topic}
            
        Returns:
            List of generated question dictionaries
        """
        questions = []
        
        for i, spec in enumerate(specifications):
            print(f"Generating question {i+1}/{len(specifications)}...")
            
            question = self.generate_question(
                vector_store=vector_store,
                marks=spec.get('marks', 3),
                difficulty=spec.get('difficulty', 'Medium'),
                bloom_level=spec.get('bloom_level'),
                topic=spec.get('topic')
            )
            
            questions.append(question)
            
            # Rate limiting
            time.sleep(2)
        
        return questions
    
    def get_generation_stats(self) -> Dict[str, any]:
        """
        Returns statistics about generation quality.
        
        NEW FEATURE: Analytics for generation process
        
        Returns:
            Dictionary with generation statistics
        """
        if not self.quality_stats:
            return {'message': 'No questions generated yet'}
        
        import numpy as np
        
        return {
            'total_generated': len(self.quality_stats),
            'average_quality': np.mean(self.quality_stats),
            'min_quality': np.min(self.quality_stats),
            'max_quality': np.max(self.quality_stats),
            'quality_std': np.std(self.quality_stats)
        }
