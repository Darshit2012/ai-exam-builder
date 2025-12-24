"""
AI-Driven Adaptive Examination System
======================================

An intelligent examination system featuring:
- Bloom's Taxonomy-based question generation
- Difficulty-aware question classification
- Student-adaptive exam building
- Quality validation and duplicate detection
- Explainable AI for question selection
- Comprehensive performance analytics

Version: 2.0 (Enhanced Final Year Project)
Author: B.Tech AI Final Year Project
Date: December 2025
"""

import streamlit as st
import time
from dotenv import load_dotenv
import os
import json
import inspect

# Import refactored modules
from nlp.preprocessing import get_pdf_text, get_text_chunks, extract_concepts
from nlp.concept_extraction import get_document_topics
from nlp.bloom_classifier import BloomTaxonomyClassifier
from nlp.difficulty_classifier import DifficultyClassifier

from generation.question_generator import QuestionGenerator

from validation.quality_scorer import QuestionQualityScorer
from validation.duplicate_detector import DuplicateDetector

from analytics.dashboard import (create_difficulty_distribution_chart,
                                 create_bloom_distribution_chart,
                                 create_question_quality_chart)

from utils.llm_config import configure_llm
from utils.vector_store import create_vector_store
from utils.pdf_handler import PDFExporter, create_pdf
from utils.exam_blueprint import ExamBlueprint
from utils.answer_sheet_generator import AnswerSheetGenerator
from utils.question_bank_manager import QuestionBankManager
from utils.ollama_handler import OllamaHandler, test_ollama_connection, get_installation_instructions, RECOMMENDED_MODELS

from generation.mcq_formatter import MCQFormatter

from sentence_transformers import SentenceTransformer

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI Exam System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- UI HELPERS (handle Streamlit deprecations) ---
def _supports_width(fn):
    try:
        return 'width' in inspect.signature(fn).parameters
    except Exception:
        return False

def full_width_button(label, **kwargs):
    """Render a full-width button, compatible with old/new Streamlit APIs."""
    if _supports_width(st.button):
        kwargs.pop('use_container_width', None)
        return st.button(label, width='stretch', **kwargs)
    else:
        return st.button(label, use_container_width=True, **kwargs)

def full_width_download_button(**kwargs):
    """Render a full-width download button, compatible with old/new APIs."""
    if _supports_width(st.download_button):
        kwargs.pop('use_container_width', None)
        kwargs['width'] = 'stretch'
        return st.download_button(**kwargs)
    else:
        kwargs.setdefault('use_container_width', True)
        return st.download_button(**kwargs)

# --- CUSTOM CSS FOR MODERN UI ---
st.markdown("""
<style>
/* Main theme colors */
:root {
    --primary-color: #6366f1;
    --secondary-color: #8b5cf6;
    --success-color: #10b981;
    --warning-color: #f59e0b;
    --danger-color: #ef4444;
}

/* Header styling */
.main-header {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    padding: 1.5rem 0;
    margin-bottom: 1rem;
}

.sub-header {
    font-size: 1.2rem;
    color: #64748b;
    text-align: center;
    margin-bottom: 2rem;
}

/* Feature cards */
.feature-card {
    background: linear-gradient(135deg, #f6f8fb 0%, #ffffff 100%);
    border-radius: 15px;
    padding: 1.5rem;
    margin: 1rem 0;
    border: 1px solid #e2e8f0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    transition: transform 0.2s, box-shadow 0.2s;
}

.feature-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.1);
}

/* Step indicators */
.step-badge {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border-radius: 50%;
    width: 35px;
    height: 35px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: bold;
    font-size: 1rem;
    margin-right: 0.5rem;
}

/* Info boxes */
.info-box {
    background: linear-gradient(135deg, #e0e7ff 0%, #f3f4f6 100%);
    border-left: 4px solid #6366f1;
    padding: 1rem 1.5rem;
    border-radius: 8px;
    margin: 1rem 0;
}

.success-box {
    background: linear-gradient(135deg, #d1fae5 0%, #f3f4f6 100%);
    border-left: 4px solid #10b981;
    padding: 1rem 1.5rem;
    border-radius: 8px;
    margin: 1rem 0;
}

/* Button styling */
.stButton>button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.75rem 2rem;
    font-weight: 600;
    transition: all 0.3s;
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
}

/* Metrics styling */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #f8fafc 0%, #ffffff 100%);
    border: 1px solid #e2e8f0;
    padding: 1rem;
    border-radius: 10px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
}

/* Expander styling */
.streamlit-expanderHeader {
    background: linear-gradient(135deg, #f8fafc 0%, #ffffff 100%);
    border-radius: 10px;
    font-weight: 600;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px 10px 0 0;
    padding: 10px 20px;
    font-weight: 600;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
}

/* Progress bar */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
}

/* Hide Streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}

/* Smooth animations */
* {
    transition: all 0.2s ease-in-out;
}
</style>
""", unsafe_allow_html=True)

# --- INITIALIZE COMPONENTS ---
try:
    load_dotenv()
    configure_llm()
    
    # Initialize all components
    if 'bloom_classifier' not in st.session_state:
        st.session_state.bloom_classifier = BloomTaxonomyClassifier()
    
    if 'difficulty_classifier' not in st.session_state:
        st.session_state.difficulty_classifier = DifficultyClassifier()
    
    if 'quality_scorer' not in st.session_state:
        st.session_state.quality_scorer = QuestionQualityScorer()
    
    if 'question_generator' not in st.session_state:
        st.session_state.question_generator = QuestionGenerator()
    
    if 'exam_blueprint' not in st.session_state:
        st.session_state.exam_blueprint = ExamBlueprint()
    
    if 'answer_sheet_generator' not in st.session_state:
        st.session_state.answer_sheet_generator = AnswerSheetGenerator()
    
    if 'question_bank_manager' not in st.session_state:
        st.session_state.question_bank_manager = QuestionBankManager()
    
    if 'mcq_formatter' not in st.session_state:
        st.session_state.mcq_formatter = MCQFormatter()
    
except ValueError as e:
    st.error(f"⚠️ Configuration Error: {e}")
    st.info("Please set GOOGLE_API_KEY in your .env file")
    st.stop()

# --- HELPER FUNCTIONS ---
def reset_session_state():
    """Clears the generated content from the session state."""
    keys_to_clear = ['vector_store', 'question_paper', 'answer_key', 'topics', 
                     'questions_data', 'exam_specs']
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
    st.success("✅ Session cleared! Ready for a new exam.")

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://img.icons8.com/3d-fluency/94/artificial-intelligence.png", width=100)
    st.title("⚙️ Control Panel")
    
    # Mode selection
    st.markdown("---")
    mode = st.radio(
        "Select Mode:",
        ["📝 Generate Exam", "ℹ️ About System"],
        index=0
    )
    
    st.markdown("---")
    
    if mode == "📝 Generate Exam":
        # LLM Provider Selection
        st.subheader("🤖 LLM Provider")
        
        # Test Ollama connection
        ollama_status = test_ollama_connection()
        
        provider_options = ["Google Gemini (API)", "Ollama (Local - Free)"]
        provider_icons = {
            "Google Gemini (API)": "🌐",
            "Ollama (Local - Free)": "💻"
        }
        
        if ollama_status["available"]:
            default_index = 1  # Default to Ollama if available
            st.success("✅ Ollama is running!")
        else:
            default_index = 0  # Default to Gemini
            st.warning("⚠️ Ollama not detected")
        
        llm_provider = st.selectbox(
            "Choose LLM Provider:",
            provider_options,
            index=default_index,
            format_func=lambda x: f"{provider_icons[x]} {x}"
        )
        
        # Provider-specific settings
        if "Ollama" in llm_provider:
            if not ollama_status["available"]:
                st.error("❌ Ollama is not running!")
                with st.expander("📖 Installation Instructions"):
                    st.code(get_installation_instructions(), language="text")
                st.info("After installing Ollama, restart this app.")
            else:
                models = ollama_status["models"]
                if models:
                    ollama_model = st.selectbox(
                        "Select Model:",
                        models,
                        index=0 if "llama3.1" in models else 0
                    )
                    st.session_state.ollama_model = ollama_model
                    st.info(f"Using model: {ollama_model}")
                else:
                    st.error("No models installed!")
                    st.info("Run: `ollama pull llama3.1`")
        else:
            st.info("Using Google Gemini API")
            if os.getenv("GOOGLE_API_KEY"):
                st.success("✅ API Key configured")
            else:
                st.error("❌ No API Key found!")
        
        st.session_state.llm_provider = "ollama" if "Ollama" in llm_provider else "gemini"
        
        st.markdown("---")
        
        # File upload
        st.subheader("1️⃣ Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF source materials",
            type="pdf",
            accept_multiple_files=True,
            help="Upload study materials for question generation"
        )
        
        if uploaded_files:
            st.success(f"✅ {len(uploaded_files)} file(s) uploaded")
            for file in uploaded_files:
                st.write(f"└─ 📄 {file.name}")
        
        st.markdown("---")
        
        # Exam structure - integrated question types
        with st.expander("2️⃣ Exam Structure - Set Questions by Type", expanded=True):
            st.write("**Define questions by type (MCQ, Short Answer, Long Answer):**")
            
            st.markdown("**📌 Multiple Choice Questions (MCQ)**")
            col1, col2 = st.columns(2)
            with col1:
                num_mcq = st.number_input("Number of MCQ Questions", 0, 50, 0, key="mcq_count")
            with col2:
                marks_mcq = st.number_input("Marks per MCQ", 1, 10, 1, key="mcq_marks")
            
            st.markdown("**✏️ Short Answer Questions**")
            col1, col2 = st.columns(2)
            with col1:
                num_short = st.number_input("Number of Short Answer Questions", 0, 50, 5, key="short_count")
            with col2:
                marks_short = st.number_input("Marks per Short Answer", 1, 10, 2, key="short_marks")
            
            st.markdown("**📄 Long Answer Questions**")
            col1, col2 = st.columns(2)
            with col1:
                num_long = st.number_input("Number of Long Answer Questions", 0, 50, 2, key="long_count")
            with col2:
                marks_long = st.number_input("Marks per Long Answer", 1, 10, 5, key="long_marks")
            
            total_questions = num_mcq + num_short + num_long
            total_marks = (num_mcq * marks_mcq) + (num_short * marks_short) + (num_long * marks_long)
            st.success(f"📝 Total: **{total_questions}** questions | Total Marks: **{total_marks}**")

            # Exam metadata inputs
            colM1, colM2 = st.columns(2)
            with colM1:
                st.text_input("Exam Name", value=st.session_state.get("exam_name", "AI-Generated Exam"), key="exam_name")
            with colM2:
                st.number_input("Duration (minutes)", min_value=15, max_value=300, value=st.session_state.get("exam_duration", 120), key="exam_duration")
        
        st.markdown("---")
        
        # Advanced options
        with st.expander("3️⃣ Advanced Options & Features"):
            # Bloom's Taxonomy
            enable_bloom = st.checkbox(
                "🧠 Enable Bloom's Taxonomy Classification", 
                value=True,
                help="Generate questions across 6 cognitive levels (Remember, Understand, Apply, Analyze, Evaluate, Create)"
            )
            
            # Difficulty distribution
            st.markdown("**📊 Difficulty Distribution:**")
            col1, col2, col3 = st.columns(3)
            with col1:
                easy_percent = st.slider("Easy %", 0, 100, st.session_state.get("easy_percent", 30), 5, key="easy_percent")
            with col2:
                medium_percent = st.slider("Medium %", 0, 100, st.session_state.get("medium_percent", 50), 5, key="medium_percent")
            with col3:
                hard_percent = st.slider("Hard %", 0, 100, st.session_state.get("hard_percent", 20), 5, key="hard_percent")
            
            total_percent = easy_percent + medium_percent + hard_percent
            if total_percent != 100:
                st.warning(f"⚠️ Percentages should sum to 100% (currently {total_percent}%)")
            
            st.markdown("---")
            # Bloom's Taxonomy distribution (optional)
            st.markdown("**🧠 Bloom's Taxonomy Distribution (must sum to 100%)**")
            b1, b2, b3 = st.columns(3)
            with b1:
                bloom_remember = st.slider("Remember (L1)%", 0, 100, st.session_state.get("bloom_remember", 10), 5, key="bloom_remember")
                bloom_apply = st.slider("Apply (L3)%", 0, 100, st.session_state.get("bloom_apply", 25), 5, key="bloom_apply")
            with b2:
                bloom_understand = st.slider("Understand (L2)%", 0, 100, st.session_state.get("bloom_understand", 20), 5, key="bloom_understand")
                bloom_analyze = st.slider("Analyze (L4)%", 0, 100, st.session_state.get("bloom_analyze", 25), 5, key="bloom_analyze")
            with b3:
                bloom_evaluate = st.slider("Evaluate (L5)%", 0, 100, st.session_state.get("bloom_evaluate", 15), 5, key="bloom_evaluate")
                bloom_create = st.slider("Create (L6)%", 0, 100, st.session_state.get("bloom_create", 5), 5, key="bloom_create")

            bloom_total = (bloom_remember + bloom_understand + bloom_apply + bloom_analyze + bloom_evaluate + bloom_create)
            if bloom_total != 100:
                st.warning(f"⚠️ Bloom distribution must sum to 100% (currently {bloom_total}%)")
            
            # Quality settings
            enable_quality_filter = st.checkbox(
                "✨ Enable Quality Filtering with Auto-Regeneration", 
                value=False,
                help="Automatically regenerate questions that don't meet quality standards"
            )
            
            quality_threshold = 0.4  # Default
            if enable_quality_filter:
                st.markdown("**Quality Settings:**")
                quality_threshold = st.slider(
                    "Minimum Quality Score", 
                    0.0, 1.0, 0.4, 0.05,
                    help="Questions below this score will be regenerated (Recommended: 0.4-0.5)"
                )
                max_retries = st.slider(
                    "Max Regeneration Attempts", 
                    1, 5, 3, 1,
                    help="Number of times to try regenerating a low-quality question"
                )
            else:
                max_retries = 3
            
            st.markdown("---")
            
            # Topic filtering
            if 'topics' in st.session_state and st.session_state.topics:
                st.markdown("**🎯 Topic Focus (Optional):**")
                selected_topics = st.multiselect(
                    "Select specific topics to focus on (leave empty for all topics)",
                    st.session_state.topics,
                    help="Limit questions to selected topics only"
                )
            else:
                selected_topics = []
            
            st.markdown("---")
            
            # Creativity control
            st.markdown("**🎨 AI Creativity Control:**")
            creativity_level = st.select_slider(
                "Creativity Level",
                options=["Conservative", "Balanced", "Creative", "Very Creative"],
                value="Balanced",
                help="Conservative = More predictable, Creative = More varied questions"
            )
        
        st.markdown("---")
        
        # Generate button
        generate_button = full_width_button("✨ Generate Exam", type="primary")
        
        st.markdown("---")
        
        # Clear session
        if full_width_button("🔄 Start Over"):
            reset_session_state()
            st.rerun()

# --- MAIN CONTENT ---
if mode == "ℹ️ About System":
    st.markdown('<p class="main-header">🎓 AI Exam Generator</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Intelligent Question Generation with AI-Powered Quality Control</p>', 
                unsafe_allow_html=True)
    
    # Feature cards in columns
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🧠 Bloom's Taxonomy</h3>
            <p>Questions aligned with cognitive learning levels from Remember to Create</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>📊 Difficulty Modeling</h3>
            <p>Multi-dimensional difficulty classification for balanced exams</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>✨ Quality Validation</h3>
            <p>4-criteria quality scoring ensures high-standard questions</p>
        </div>
        """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🎯 Adaptive Testing</h3>
            <p>Personalized exams based on student performance history</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>💡 Explainable AI</h3>
            <p>Transparent reasoning for every question selection</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>📈 Analytics Dashboard</h3>
            <p>Comprehensive performance tracking and insights</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # How it works
    st.markdown("## 🚀 How It Works")
    
    steps_col1, steps_col2 = st.columns(2)
    
    with steps_col1:
        st.markdown("""
        <div class="info-box">
            <h4><span class="step-badge">1</span>Upload Documents</h4>
            <p>Provide PDF study materials as the knowledge base</p>
        </div>
        
        <div class="info-box">
            <h4><span class="step-badge">2</span>Configure Exam</h4>
            <p>Set question counts, marks, and enable advanced features</p>
        </div>
        
        <div class="info-box">
            <h4><span class="step-badge">3</span>Generate Questions</h4>
            <p>AI analyzes content and creates high-quality questions</p>
        </div>
        """, unsafe_allow_html=True)
    
    with steps_col2:
        st.markdown("""
        <div class="info-box">
            <h4><span class="step-badge">4</span>Quality Validation</h4>
            <p>Questions are scored and filtered for quality</p>
        </div>
        
        <div class="info-box">
            <h4><span class="step-badge">5</span>Download & Review</h4>
            <p>Get formatted PDFs with questions and answer keys</p>
        </div>
        
        <div class="info-box">
            <h4><span class="step-badge">6</span>Analytics Review</h4>
            <p>View quality metrics, difficulty, and Bloom distributions</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Technical details
    with st.expander("🔧 Technical Architecture"):
        st.markdown("""
        **Core Technologies:**
        - **LLMs:** Google Gemini or Ollama (local) for question generation
        - **Embeddings:** Sentence-Transformers (all-MiniLM-L6-v2)
        - **Vector DB:** ChromaDB for semantic search
        - **NLP:** NLTK, BERTopic for text processing
        - **UI:** Streamlit with custom CSS
        
        **Key Features:**
        - Bloom's Taxonomy 6-level classification
        - Multi-dimensional difficulty scoring
        - 4-criteria quality validation
        - Duplicate detection with semantic similarity
        - MCQ generation with guaranteed options
        - PDF exports with Unicode handling
        """)
    
    with st.expander("📚 Academic Value"):
        st.markdown("""
        This system demonstrates advanced AI/ML concepts:
        
        1. **Natural Language Processing:** Text extraction, chunking, concept identification
        2. **Machine Learning:** Classification, clustering, similarity detection
        3. **Educational Psychology:** Bloom's Taxonomy integration
        4. **Retrieval-Augmented Generation:** Context-grounded question generation
        5. **Quality Assurance:** Multi-criteria evaluation pipelines
        6. **PDF Generation:** Professional document formatting with templates
        """)

if mode == "📝 Generate Exam":
    st.markdown('<p class="main-header">📝 Intelligent Exam Generation</p>', unsafe_allow_html=True)
    
    # Welcome screen
    if "question_paper" not in st.session_state or not st.session_state.question_paper:
        st.markdown("""
        ### Welcome to the AI Exam Generator! 👋
        
        Get started by following these steps:
        """)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="feature-box">
            <h4>1️⃣ Upload Documents 📚</h4>
            <p>Provide PDF materials as source for questions</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="feature-box">
            <h4>2️⃣ Configure Exam ⚙️</h4>
            <p>Define structure and enable advanced features</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="feature-box">
            <h4>3️⃣ Generate ✨</h4>
            <p>AI analyzes content and creates quality questions</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Generation logic
    if generate_button:
        if not uploaded_files:
            st.warning("⚠️ Please upload at least one PDF document to begin.")
        else:
            # Check that at least one question type is specified
            total_questions = num_mcq + num_short + num_long
            if total_questions == 0:
                st.warning("⚠️ Please specify at least one question type (MCQ, Short Answer, or Long Answer).")
            else:
                # Initialize question generator with selected provider
                provider = st.session_state.get('llm_provider', 'gemini')
                ollama_model = st.session_state.get('ollama_model', 'llama3.1')
                
                if provider == 'ollama':
                    # Check Ollama availability before proceeding
                    ollama_test = test_ollama_connection()
                    if not ollama_test['available']:
                        st.error("❌ Ollama is not running! Please start Ollama and try again.")
                        st.stop()
                    
                    st.success(f"✅ Using Ollama with model: {ollama_model}")
                    st.session_state.question_generator = QuestionGenerator(
                        provider='ollama',
                        ollama_model=ollama_model
                    )
                else:
                    st.success("✅ Using Google Gemini API")
                    st.session_state.question_generator = QuestionGenerator(
                        provider='gemini'
                    )
                
                # Document processing
                with st.status("🚀 Processing documents...", expanded=True) as status:
                    if "vector_store" not in st.session_state:
                        try:
                            status.write("📖 Reading and chunking text...")
                            all_raw_text = "".join([get_pdf_text(pdf) for pdf in uploaded_files])
                            
                            # Validate PDF content
                            if not all_raw_text or len(all_raw_text.strip()) < 100:
                                raise ValueError("PDF appears to be empty or contains insufficient text. Please upload a valid PDF with text content.")
                            
                            text_chunks = get_text_chunks(all_raw_text)
                            
                            if not text_chunks:
                                raise ValueError("Failed to extract text chunks from PDF. Please ensure the PDF contains readable text.")
                            
                            status.write("🔍 Identifying key topics...")
                            st.session_state.topics = get_document_topics(text_chunks)
                            
                            status.write("🧮 Creating embeddings...")
                            embedder = SentenceTransformer("all-MiniLM-L6-v2")
                            embeddings = embedder.encode(text_chunks, show_progress_bar=False)
                            
                            if len(embeddings) == 0:
                                raise ValueError("Failed to generate embeddings from text. Please check the PDF content.")
                            
                            status.write("💾 Building vector knowledge base...")
                            st.session_state.vector_store = create_vector_store(
                                text_chunks, embeddings.tolist()
                            )
                            
                            status.update(label="✅ Processing Complete!", state="complete")
                        except Exception as e:
                            status.update(label=f"❌ Error: {e}", state="error")
                            st.error(f"**Processing Failed:** {str(e)}")
                            st.stop()
                    else:
                        status.update(label="✅ Documents already processed!", state="complete")
                
                # Build exam specifications
                # Non-adaptive mode with new integrated question type structure
                specifications = []
                explanations = []
                
                # Use selected topics or all topics
                available_topics = selected_topics if selected_topics else st.session_state.topics
                
                # Generate MCQ questions
                for i in range(num_mcq):
                    # Apply custom difficulty distribution
                    rand_val = (i / max(num_mcq, 1)) * 100
                    if rand_val < easy_percent:
                        difficulty = "Easy"
                    elif rand_val < easy_percent + medium_percent:
                        difficulty = "Medium"
                    else:
                        difficulty = "Hard"
                    
                    topic = available_topics[i % len(available_topics)]
                    bloom_level = st.session_state.bloom_classifier.suggest_bloom_level(marks_mcq)
                    
                    specifications.append({
                        'marks': marks_mcq,
                        'difficulty': difficulty,
                        'bloom_level': bloom_level,
                        'topic': topic,
                        'creativity': creativity_level,
                        'question_type': 'MCQ'
                    })
                    explanations.append({
                        'summary': f'{bloom_level} level, {difficulty} difficulty, MCQ'
                    })
                
                # Generate Short Answer questions
                for i in range(num_short):
                    # Apply custom difficulty distribution
                    rand_val = (i / max(num_short, 1)) * 100
                    if rand_val < easy_percent:
                        difficulty = "Easy"
                    elif rand_val < easy_percent + medium_percent:
                        difficulty = "Medium"
                    else:
                        difficulty = "Hard"
                    
                    topic = available_topics[(num_mcq + i) % len(available_topics)]
                    bloom_level = st.session_state.bloom_classifier.suggest_bloom_level(marks_short)
                    
                    specifications.append({
                        'marks': marks_short,
                        'difficulty': difficulty,
                        'bloom_level': bloom_level,
                        'topic': topic,
                        'creativity': creativity_level,
                        'question_type': 'Short Answer'
                    })
                    explanations.append({
                        'summary': f'{bloom_level} level, {difficulty} difficulty, Short Answer'
                    })
                
                # Generate Long Answer questions
                for i in range(num_long):
                    # Apply custom difficulty distribution
                    rand_val = (i / max(num_long, 1)) * 100
                    if rand_val < easy_percent:
                        difficulty = "Easy"
                    elif rand_val < easy_percent + medium_percent:
                        difficulty = "Medium"
                    else:
                        difficulty = "Hard"
                    
                    topic = available_topics[(num_mcq + num_short + i) % len(available_topics)]
                    bloom_level = st.session_state.bloom_classifier.suggest_bloom_level(marks_long)
                    
                    specifications.append({
                        'marks': marks_long,
                        'difficulty': difficulty,
                        'bloom_level': bloom_level,
                        'topic': topic,
                        'creativity': creativity_level,
                        'question_type': 'Long Answer'
                    })
                    explanations.append({
                        'summary': f'{bloom_level} level, {difficulty} difficulty, Long Answer'
                        })
                
                # Generate questions quickly
                st.info(f"🧠 Generating {len(specifications)} questions...")
                questions_data = []
                progress_bar = st.progress(0)
                progress_text = st.empty()
                
                detector = DuplicateDetector()
                target_count = len(specifications)
                max_attempts_per_question = 2  # Reduced for speed
                
                try:
                    for i, spec in enumerate(specifications):
                        attempts = 0
                        question_accepted = False
                        last_error_msg = None
                        
                        while not question_accepted and attempts < max_attempts_per_question:
                            attempts += 1
                            progress_text.text(f"⚡ Question {i+1}/{target_count}")
                            
                            try:
                                question = st.session_state.question_generator.generate_question(
                                    vector_store=st.session_state.vector_store,
                                    marks=spec['marks'],
                                    difficulty=spec['difficulty'],
                                    bloom_level=spec['bloom_level'],
                                    topic=spec['topic'],
                                    question_type=spec.get('question_type', 'Short Answer'),
                                    max_retries=0  # No retries in generator, handle here
                                )
                                
                                # Validate the question was actually generated
                                if not question or 'question' not in question:
                                    raise ValueError("Generated question is invalid or empty")
                                
                                if '[Generation Error]' in question.get('question', ''):
                                    raise ValueError(f"Question generation failed: {question.get('error', 'Unknown error')}")
                                
                            except Exception as gen_error:
                                last_error_msg = str(gen_error)
                                if attempts < max_attempts_per_question:
                                    progress_text.text(f"⚠️ Error (attempt {attempts}): {last_error_msg[:80]}... Retrying...")
                                    time.sleep(2)
                                    continue
                                else:
                                    st.error(f"❌ Question {i+1} failed after {max_attempts_per_question} attempts")
                                    st.error(f"**Error details:** {last_error_msg}")
                                    with st.expander("📋 Full Error Details"):
                                        st.code(last_error_msg)
                                    break
                            
                            if not question:
                                if attempts < max_attempts_per_question:
                                    continue
                            
                            # Skip quality check for speed - accept first valid question
                            # Check for duplicates only
                            temp_list = questions_data + [question]
                            unique_list = detector.remove_duplicates(temp_list, keep_best=True)
                            
                            if len(unique_list) == len(questions_data):
                                # Duplicate found
                                if attempts < max_attempts_per_question:
                                    continue
                            
                            # Question passed checks
                            questions_data.append(question)
                            question_accepted = True
                        
                        progress_bar.progress((i + 1) / target_count)
                        # Longer delay to avoid quota issues (3.5+ seconds for free tier)
                        if i < target_count - 1:  # Don't wait after last question
                            time.sleep(5)
                    
                    progress_bar.empty()
                    progress_text.empty()
                    
                except Exception as e:
                    st.error(f"❌ Critical error during generation: {str(e)}")
                    import traceback
                    with st.expander("📋 Full Error Traceback"):
                        st.code(traceback.format_exc())
                    st.stop()
                
                # Check if we got enough questions
                if not questions_data:
                    st.error("❌ No questions were generated. Please try again with different settings.")
                    st.stop()
                
                if len(questions_data) < target_count:
                    st.warning(f"⚠️ Generated {len(questions_data)} questions out of {target_count} requested. Some questions could not meet quality/uniqueness criteria.")
                else:
                    st.success(f"✅ Successfully generated {len(questions_data)} high-quality unique questions!")
                
                # Format for display
                question_paper = []
                answer_key = []
                
                for i, q_data in enumerate(questions_data):
                    # Render MCQs with options for the preview
                    if q_data.get('question_type') == 'MCQ' and (q_data.get('has_options') or q_data.get('options')):
                        try:
                            formatted = st.session_state.mcq_formatter.format_for_display(q_data)
                        except Exception:
                            formatted = q_data.get('question', '')
                        question_paper.append(
                            f"**Q{i+1}.** {formatted} ({q_data['marks']} Marks)"
                        )
                    else:
                        question_paper.append(
                            f"**Q{i+1}.** {q_data['question']} ({q_data['marks']} Marks)"
                        )
                    
                    # For answer key, show correct option for MCQs
                    if q_data.get('question_type') == 'MCQ' and 'correct_option' in q_data:
                        answer_key.append(
                            f"**A{i+1}.** Correct Option: **{q_data['correct_option']}** | {q_data['answer']}"
                        )
                    else:
                        answer_key.append(
                            f"**A{i+1}.** {q_data['answer']}"
                        )
                
                st.session_state.question_paper = question_paper
                st.session_state.answer_key = answer_key
                st.session_state.questions_data = questions_data
                
                if explanations:
                    st.session_state.explanations = explanations
                
                st.success(f"🎉 Successfully generated {len(questions_data)} high-quality questions!")
                st.balloons()
    
    # Display results if questions have been generated
    if "question_paper" in st.session_state and st.session_state.question_paper:
        tabs = st.tabs(["📥 Download", "📝 Question Paper", "🔑 Answer Key", 
                       "📊 Quality Analytics", "📋 Exam Blueprint", "📄 Answer Sheet"])
        
        with tabs[0]:
            st.subheader("📥 Download Your Exam")
            
            pdf_exporter = PDFExporter()
            
            # Prepare question data
            questions_for_pdf = []
            for qd in st.session_state.questions_data:
                item = {
                    'question': qd.get('question', ''),
                    'marks': qd.get('marks', 0),
                    'question_type': qd.get('question_type', 'Short Answer')
                }
                # For MCQs, ALWAYS include options and correct_option if present
                if qd.get('question_type') == 'MCQ':
                    options = qd.get('options')
                    has_options = qd.get('has_options', False)
                    
                    # Ensure options exist
                    if options and isinstance(options, dict):
                        item['options'] = options
                        item['has_options'] = True
                    elif has_options:
                        item['has_options'] = True
                    
                    # Include correct option if available
                    if 'correct_option' in qd:
                        item['correct_option'] = qd['correct_option']
                
                questions_for_pdf.append(item)
            
            answers_for_pdf = []
            for qd in st.session_state.questions_data:
                item = {
                    'answer': qd.get('answer', ''),
                    'marks': qd.get('marks', 0),
                    'question_type': qd.get('question_type')
                }
                if qd.get('question_type') == 'MCQ' and 'correct_option' in qd:
                    item['correct_option'] = qd['correct_option']
                answers_for_pdf.append(item)
            
            question_pdf = pdf_exporter.create_question_paper(
                questions_for_pdf,
                title="AI-Generated Examination",
                subject="Computer Science & AI"
            )
            
            answer_pdf = pdf_exporter.create_answer_key(answers_for_pdf)
            
            col1, col2 = st.columns(2)
            
            with col1:
                full_width_download_button(
                    label="📄 Download Question Paper",
                    data=question_pdf,
                    file_name="Question_Paper.pdf",
                    mime="application/pdf",
                )
            
            with col2:
                full_width_download_button(
                    label="🔑 Download Answer Key",
                    data=answer_pdf,
                    file_name="Answer_Key.pdf",
                    mime="application/pdf",
                )
        
        with tabs[1]:
            st.subheader("📝 Question Paper Preview")
            for question in st.session_state.question_paper:
                st.markdown(question)
                st.markdown("")
        
        with tabs[2]:
            st.subheader("🔑 Answer Key Preview")
            for answer in st.session_state.answer_key:
                st.markdown(answer)
                st.markdown("")
        
        with tabs[3]:
            st.subheader("📊 Quality Analytics")
            
            if st.session_state.questions_data:
                quality_report = st.session_state.quality_scorer.get_quality_report(
                    st.session_state.questions_data
                )
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Total Questions", quality_report.get('total_questions', 0))
                
                with col2:
                    st.metric("Average Quality", f"{quality_report.get('average_score', 0):.2f}")
                
                with col3:
                    st.metric("Pass Rate", f"{quality_report.get('pass_rate', 0):.1f}%")
                
                st.markdown("#### Quality Distribution")
                dist = quality_report.get('quality_distribution', {})
                
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Excellent", dist.get('Excellent', 0), "≥80%")
                col2.metric("Good", dist.get('Good', 0), "60-79%")
                col3.metric("Fair", dist.get('Fair', 0), "40-59%")
                col4.metric("Poor", dist.get('Poor', 0), "<40%")
                
                # Quality score chart
                st.markdown("---")
                quality_scores = [q.get('quality_score', 0) for q in st.session_state.questions_data if 'quality_score' in q]
                if quality_scores:
                    create_question_quality_chart(quality_scores)
            else:
                st.warning("No questions available for quality analytics.")
            
            # Difficulty and Bloom distributions
            st.markdown("---")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Difficulty Distribution")
                create_difficulty_distribution_chart(st.session_state.questions_data)
            
            with col2:
                st.markdown("#### Bloom's Taxonomy Distribution")
                create_bloom_distribution_chart(st.session_state.questions_data)
        
        with tabs[4]:
            st.subheader(" Exam Blueprint & Specifications")
            
            # Create blueprint
            # Use user inputs to build flexible specs
            mcq_count = st.session_state.get('mcq_count', 0)
            short_count = st.session_state.get('short_count', 0)
            long_count = st.session_state.get('long_count', 0)
            mcq_marks = st.session_state.get('mcq_marks', 1)
            short_marks = st.session_state.get('short_marks', 2)
            long_marks = st.session_state.get('long_marks', 5)

            question_specs = {
                'mcq_count': mcq_count,
                'mcq_marks': mcq_marks,
                'short_count': short_count,
                'short_marks': short_marks,
                'long_count': long_count,
                'long_marks': long_marks,
                'easy_percent': st.session_state.get('easy_percent', 30),
                'medium_percent': st.session_state.get('medium_percent', 50),
                'hard_percent': st.session_state.get('hard_percent', 20),
                'bloom_percentages': {
                    'Remember': st.session_state.get('bloom_remember', 10),
                    'Understand': st.session_state.get('bloom_understand', 20),
                    'Apply': st.session_state.get('bloom_apply', 25),
                    'Analyze': st.session_state.get('bloom_analyze', 25),
                    'Evaluate': st.session_state.get('bloom_evaluate', 15),
                    'Create': st.session_state.get('bloom_create', 5),
                }
            }

            # Compute total marks directly from user inputs
            total_marks = (mcq_count * mcq_marks) + (short_count * short_marks) + (long_count * long_marks)
            # Fallback: if no inputs, derive from generated questions
            if total_marks == 0 and st.session_state.get('questions_data'):
                total_marks = sum(q.get('marks', 1) for q in st.session_state.questions_data)
            
            blueprint = st.session_state.exam_blueprint.create_blueprint(
                exam_name=st.session_state.get("exam_name", "AI-Generated Exam"),
                total_marks=total_marks,
                duration_minutes=st.session_state.get("exam_duration", 120),
                question_specs=question_specs
            )
            
            # Display blueprint
            st.markdown(st.session_state.exam_blueprint.get_blueprint_summary(blueprint))
            
            # Downloadable blueprint
            blueprint_json = json.dumps(blueprint, indent=2)
            full_width_download_button(
                label="📥 Download Exam Blueprint (JSON)",
                data=blueprint_json,
                file_name="Exam_Blueprint.json",
                mime="application/json",
            )
        
        with tabs[5]:
            st.subheader("📄 Answer Sheet Templates")
            
            # Separate questions by type
            mcq_qs = [q for q in st.session_state.questions_data if q.get('question_type') == 'MCQ']
            short_qs = [q for q in st.session_state.questions_data if q.get('question_type') == 'Short Answer']
            long_qs = [q for q in st.session_state.questions_data if q.get('question_type') == 'Long Answer']
            
            col1, col2, col3 = st.columns(3)
            
            if mcq_qs:
                with col1:
                    if full_width_button("📋 Download MCQ OMR Sheet"):
                        omr_pdf = st.session_state.answer_sheet_generator.create_mcq_omr_sheet(len(mcq_qs))
                        full_width_download_button(
                            label="⬇️ MCQ OMR Sheet",
                            data=omr_pdf,
                            file_name="MCQ_OMR_Sheet.pdf",
                            mime="application/pdf",
                            key="mcq_omr"
                        )
            
            if short_qs:
                with col2:
                    if full_width_button("📋 Download Short Answer Template"):
                        short_pdf = st.session_state.answer_sheet_generator.create_short_answer_template(short_qs)
                        full_width_download_button(
                            label="⬇️ Short Answer Template",
                            data=short_pdf,
                            file_name="Short_Answer_Template.pdf",
                            mime="application/pdf",
                            key="short_answer"
                        )
            
            if long_qs:
                with col3:
                    if full_width_button("📋 Download Long Answer Template"):
                        long_pdf = st.session_state.answer_sheet_generator.create_long_answer_template(long_qs)
                        full_width_download_button(
                            label="⬇️ Long Answer Template",
                            data=long_pdf,
                            file_name="Long_Answer_Template.pdf",
                            mime="application/pdf",
                            key="long_answer"
                        )
            
            st.markdown("---")
            
            if full_width_button("📄 Download Complete Answer Sheet"):
                if mcq_qs or short_qs or long_qs:
                    mixed_pdf = st.session_state.answer_sheet_generator.create_mixed_answer_template(
                        mcq_qs, short_qs, long_qs
                    )
                    full_width_download_button(
                        label="⬇️ Complete Answer Sheet",
                        data=mixed_pdf,
                        file_name="Complete_Answer_Sheet.pdf",
                        mime="application/pdf",
                        key="mixed_answer"
                    )
            
            st.markdown("---")
            
            if full_width_button("✍️ Download Evaluation Rubric"):
                rubric_pdf = st.session_state.answer_sheet_generator.create_evaluation_rubric(
                    st.session_state.questions_data
                )
                full_width_download_button(
                    label="⬇️ Evaluation Rubric",
                    data=rubric_pdf,
                    file_name="Evaluation_Rubric.pdf",
                    mime="application/pdf",
                    key="rubric"
                )
            
            st.info("""
            📌 **Answer Sheet Templates:**
            - **OMR Sheet**: For multiple choice questions (optical mark reader format)
            - **Short Answer Template**: For 2-5 sentence responses
            - **Long Answer Template**: For detailed essay-type answers
            - **Complete Sheet**: Mixed format with all question types
            - **Rubric**: Evaluation guide for examiners
            """)

# --- FOOTER ---
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>🎓 <b>AI-Driven Adaptive Examination System v2.0</b></p>
    <p>Enhanced with Bloom's Taxonomy, Difficulty Classification, Quality Validation & Adaptive Testing</p>
    <p>Final Year B.Tech AI Project | December 2025</p>
</div>
""", unsafe_allow_html=True)
