# 🎓 AI-Driven Exam Generation System

> Intelligent exam generation with Bloom's Taxonomy, quality validation, and professional PDF exports

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Streamlit app that generates exams with Bloom-aware difficulty classification, quality validation, and professional PDF exports. Supports Google Gemini (cloud) or Ollama (local) LLMs.

## ✨ Features
- **RAG-based question generation** (Gemini or Ollama) with Bloom's Taxonomy levels + multi-dimensional difficulty
- **MCQ formatter** with guaranteed options, fallback generation, and answer key support
- **Quality validation** using 4-criteria scoring (grammar, relevance, completeness, structure)
- **Duplicate detection** with semantic similarity filtering to ensure unique questions
- **PDF exports** for question papers, answer keys, evaluation rubrics, and OMR sheets with safe Unicode handling
- **Quality analytics dashboard** showing score distributions, difficulty breakdowns, and Bloom level coverage
- **Exam blueprints** with customizable difficulty and Bloom distributions
- Local uploads stored under `data/uploaded_materials` (git-ignored)

### Quick Start
1) Python 3.12 recommended; clone the repo.  
2) Create venv: `python -m venv .venv` and activate it.  
3) Install deps: `pip install -r requirements.txt`.  
4) Env file `.env` in repo root:
```
GOOGLE_API_KEY=your_key_here   # for Gemini
# Optional Ollama (local): ensure Ollama is installed and running on localhost:11434
```
5) Run: `streamlit run app_v2.py`.  
6) Open the app (default http://localhost:8501 or the URL shown in the terminal).

### Project Structure (lean)
- `app_v2.py` — main Streamlit app (generation, quality analytics, exports)
- `generation/` — question generator, MCQ formatter, descriptive generator
- `nlp/` — preprocessing, Bloom and difficulty classifiers, topic modeling
- `validation/` — quality scorer, duplicate detector
- `analytics/` — dashboard with quality/difficulty/Bloom charts
- `utils/` — LLM config (Gemini/Ollama), vector store, PDF/export helpers, OMR templates, exam blueprint
- `data/` — `question_bank.json`, `uploaded_materials/` (ignored)
- `test_api.py` — quick API connectivity check for Gemini
- `check_models.py`, `list_models.py` — helper scripts for LLM availability

### Provider Notes
- Gemini: set `GOOGLE_API_KEY` and keep generation volumes modest on free tier.
- Ollama: install Ollama, pull a model (e.g., `ollama run llama3.1`), then select it in the sidebar.

### Development
- Main entrypoint: `streamlit run app_v2.py`
- Requirements trimmed to active code paths; legacy `src/` and duplicate docs removed.
- Keep secrets out of git (`.env` is ignored). Uploaded files and generated PDFs are git-ignored.

## 📊 Screenshots

### Question Generation
![Generate exams with custom parameters and Bloom/difficulty distributions]

### Quality Analytics
![View quality metrics, difficulty distributions, and Bloom taxonomy coverage]

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Google Gemini](https://ai.google.dev) - LLM API
- [Ollama](https://ollama.ai) - Local LLM runtime
- [Streamlit](https://streamlit.io) - Web framework
- [ChromaDB](https://www.trychroma.com) - Vector database
- [BERTopic](https://maartengr.github.io/BERTopic/) - Topic modeling
- [Sentence-Transformers](https://www.sbert.net) - Embeddings

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

Happy exam generating! 🎓
