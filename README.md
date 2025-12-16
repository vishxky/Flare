# FLARE – Fast Light ensemble Against Rogue Emails

A production-ready hybrid email spam detection pipeline combining **DistilBERT embeddings** with **LightGBM**.

![Python](https://img.shields.io/badge/python-3.9+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0+-green.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)

---

## 🎯 Overview

FLARE is a hybrid spam detection system that fuses:
- **Semantic features**: 768-dim DistilBERT [CLS] embeddings
- **Structural features**: 10 handcrafted features (punctuation density, spam keywords, etc.)

This combination achieves high accuracy while maintaining practical inference speeds.

---

## 📊 Results

| Model | Accuracy | F1-Score | ROC-AUC |
|-------|----------|----------|---------|
| Baseline (TF-IDF + Naive Bayes) | 98.71% | 0.9874 | 0.9985 |
| **Hybrid (BERT + LightGBM)** | **98.68%** | **0.9871** | **0.9992** |

> 📝 Both models achieve excellent results on the Enron dataset. The Hybrid model shows improved ROC-AUC, indicating better ranking capability.

### Structural Feature Importance

| Feature | Importance |
|---------|------------|
| `punctuation_density` | 4856.06 |
| `spam_keyword_score` | 2239.68 |
| `word_count` | 150.15 |
| `avg_word_length` | 141.20 |
| `char_count` | 73.50 |

---

## 🏗️ Architecture

```
Raw Email → Preprocessor → Features
                              ├── DistilBERT [CLS] (768-dim)
                              └── Structural Features (10-dim)
                                        ↓
                                  Fusion (778-dim)
                                        ↓
                                    LightGBM
                                        ↓
                                  Spam / Ham
```

---

## 🚀 Quick Start

### Installation

```bash
# Clone and setup
git clone https://github.com/yourusername/flare.git
cd flare

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Dataset

Download the [Enron Spam Dataset](https://www.kaggle.com/datasets/wanderfj/enron-spam) and place `enron_spam_data.csv` in `data/raw/`.

### Training (Jupyter Notebooks)

```bash
jupyter notebook notebooks/
```

Run notebooks in order:
1. `01_data_exploration.ipynb` - Explore dataset
2. `02_feature_engineering.ipynb` - Extract BERT embeddings (**GPU recommended**)
3. `03_model_training.ipynb` - Train classifiers
4. `04_evaluation.ipynb` - Evaluate models
5. `05_indic_extension.ipynb` - Test multilingual support

> 💡 **Colab**: Notebooks are Colab-compatible. Use **GPU runtime** for feature engineering.

### API Usage

```bash
# Start server
uvicorn api.main:app --reload

# Test prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"subject": "You won!", "body": "Click here to claim your prize"}'
```

### Docker Deployment

```bash
docker-compose up --build

# With GPU
docker-compose --profile gpu up --build
```

---

## 📁 Project Structure

```
flare/
├── notebooks/           # Jupyter notebooks (01-05)
├── src/
│   ├── config.py        # Configuration loader
│   ├── data/            # Data loading & preprocessing
│   ├── features/        # BERT & structural feature extraction
│   ├── models/          # LightGBM & baseline classifiers
│   └── utils/           # Evaluation & visualization
├── api/                 # FastAPI application
├── artifacts/           # Saved models, embeddings, figures
├── data/raw/            # Dataset (git-ignored)
├── config.yaml          # Configuration
├── requirements.txt     # Dependencies
├── Dockerfile           # Container config
└── docker-compose.yml   # Deployment config
```

---

## 🔧 Configuration

Edit `config.yaml`:

```yaml
embedding:
  model_name: "distilbert-base-uncased"  # or "ai4bharat/indic-bert"
  max_length: 512
  batch_size: 32

lightgbm:
  num_leaves: 31
  learning_rate: 0.05
  early_stopping_rounds: 20
```

---

## 📈 Structural Features

| Feature | Description |
|---------|-------------|
| `char_count` | Total characters |
| `word_count` | Total words |
| `punctuation_density` | Density of !, $, ? |
| `caps_ratio` | Uppercase percentage |
| `url_count` | Number of URLs |
| `email_mention_count` | Email addresses in text |
| `numeric_ratio` | Digit ratio |
| `html_tag_presence` | Contains HTML |
| `avg_word_length` | Average word length |
| `spam_keyword_score` | Suspicious keyword count |

---

## 🌐 Multilingual Support

FLARE supports Indic languages through model swapping:

```python
# For Hindi/Indic text, use ai4bharat/indic-bert
# See notebook 05_indic_extension.ipynb for details
```

---

## 📚 References

- [DistilBERT](https://huggingface.co/distilbert-base-uncased)
- [Indic-BERT](https://huggingface.co/ai4bharat/indic-bert)
- [LightGBM](https://lightgbm.readthedocs.io/)
- [Enron Dataset](https://www.kaggle.com/datasets/wanderfj/enron-spam)

---

## 📝 License

MIT License

## 🤝 Contributing

Contributions welcome! Please open an issue or PR.
