# LLM-ReSum: A Framework for LLM  \textbf{Re}flective \textbf{Sum}marization through Self-Evaluation and Improvement

A comprehensive Python framework for evaluating document summarization models and iteratively improve the summary quality using Large Language Models (LLMs). 

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Installation](#-installation)
- [Project Structure](#-project-structure)
- [Usage](#-usage)
- [Configuration](#-configuration)
- [Troubleshooting](#-troubleshooting)
- [Documentation](#-documentation)

---


## Core Capabilities
- **Reference-Free Evaluation**: Evaluate summaries without reference summaries
- **Multi-Model Evaluation**: Use multiple LLM evaluators simultaneously
- **Auto-Evaluation Metrics**: 17+ conventional metrics (ROUGE, BERT, BLEU, etc.)
- **LLM-Based Evaluation**: Advanced evaluation using large language models
- **Correlation Analysis**: Analyze correlation between metrics and human judgments
- **Multi-Dataset Support**: Evaluate across 7 different datasets


## 🚀 Quick Start

### Prerequisites
- Python 3.9+
- CUDA 11.8+ (optional, for GPU acceleration)

### Installation & Setup (5 minutes)

```bash
# 1. Clone the repository
git clone <repository-url>
cd LLM-ReSum

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify installation
python -c "from config.config import Config; print('✅ Installation successful!')"

# 4. Check logs directory
ls -la logs/
```

### First Run - Preprocess Data

```bash
# Preprocess raw datasets (requires datasets in datasets/ folder)
python preprocess_data.py

# Check results
ls -la input/eval_datasets/
```

### Run Evaluation

```bash
# Option 1: Auto-evaluation metrics only
python main_auto_evaluation.py

# Option 2: LLM-based evaluation
python main_llm_evaluation.py

# Check results
ls -la output_auto_evaluation/
```

---

## 📦 Installation

### Using Consolidated Requirements (Recommended)

```bash
# Install all dependencies in one command
pip install -r requirements.txt
```

### Verify Installation

```python
# Quick verification script
python -c "
import pandas as pd
import numpy as np
import transformers
import torch
from config.config import Config
from utils.logger import setup_logger

logger = setup_logger('verify')
logger.info('✅ All dependencies loaded successfully!')
print('Python version:', pd.__version__)
print('PyTorch version:', torch.__version__)
print('Transformers version:', transformers.__version__)
print('Config base dir:', Config.BASE_DIR)
"
```

### Troubleshooting Installation

**Issue:** `ModuleNotFoundError: No module named 'torch'`
```bash
# Install PyTorch separately (if needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**Issue:** `No space left on device`
```bash
# Reduce dependencies
pip install -r requirements.txt --no-cache-dir
```

---

## 📁 Project Structure

```
LLM-ReSum/
│
├── config/                           ← Configuration Management
│   ├── config.py                     # Centralized config system
│   └── __init__.py
│
├── utils/                            ← Utility Modules
│   ├── logger.py                     # Logging system
│   ├── file_utils.py                 # File I/O utilities
│   └── __init__.py
│
├── auto_evaluation/                  ← Auto-Evaluation Pipeline
│   ├── eval.py                       # Main auto-evaluation runner
│   ├── prepare_correlation.py        # Correlation analysis
│   ├── add_and_save.py              # Data aggregation utilities
│   ├── base_metric.py               # Base class for metrics
│   ├── evaluation_metrices/          # Metric implementations
│   │   ├── rouge.py                  # ROUGE scores
│   │   ├── bert.py                   # BERT scores
│   │   ├── bleu.py                   # BLEU scores
│   │   ├── meteor.py                 # METEOR scores
│   │   ├── chrf.py                   # CHRF scores
│   │   ├── blanc.py                  # BLANC scores
│   │   ├── summa_c.py                # SummAC scores
│   │   ├── summa_qa.py               # SummAQA scores
│   │   ├── bart_score.py             # BARTScore
│   │   ├── qa_eval.py                # QA-based evaluation
│   │   ├── quest_eval.py             # QUEST evaluation
│   │   ├── rouge_we.py               # ROUGE word embedding
│   │   ├── fre.py                    # FRE (Flesch Reading Ease)
│   │   └── dcr.py                    # DCR metrics
│   └── requirements_eval.txt         # Auto-eval dependencies
│
├── llm_evaluation/                   ← LLM-Based Evaluation
│   ├── llm_evaluation.py             # Main LLM evaluator
│   ├── generate_summary.py           # LLM summary generation
│   ├── improve_summary.py            # Summary improvement
│   ├── final_summary.py              # Final summarization
│   ├── aggregate_scores.py           # Score aggregation
│   ├── llm_config.py                 # LLM configurations
│   ├── llm_evaluation_metrices.py   # LLM-based metrics
│   ├── llm_evaluation_prompts.py    # Evaluation prompts
│   ├── scores_extract.py             # Score extraction
│   └── requirements.txt              # LLM eval dependencies
│
├── multi_agent/                      ← Multi-Agent Coordination
│   ├── averaging_score.py            # Score aggregation
│   ├── prepare_correlation_multi_agent.py  # Correlation analysis
│   └── prepare_for_correlation.py    # Data preparation
│
├── datasets/                         ← Raw Input Datasets (after rename)
│   ├── arxiv_data.xlsx
│   ├── gov_report_data.xlsx
│   ├── qags_cnn_dm_data.csv
│   ├── qags_x_sum_data.csv
│   ├── patent_sum_eval_data.xlsx
│   ├── summ_eval_data.csv
│   └── tldr_data.csv
│
├── input/                            ← Preprocessed Data
│   └── eval_datasets/                # Ready for evaluation
│       ├── arxiv_data.xlsx
│       ├── gov_report_data.xlsx
│       ├── qags_cnn_dm_data.csv
│       └── ...
│
├── output_auto_evaluation/           ← Auto-Evaluation Results
│   ├── arxiv_evaluation_scores.xlsx
│   ├── gov_report_evaluation_scores.xlsx
│   └── ...
│
├── output_llm_summary/               ← Generated Summaries
├── output_llm_evaluation/            ← LLM Evaluation Results
├── output_improved_llm_summary/      ← Improved Summaries
│
├── logs/                             ← Log Files (Auto-generated)
│   ├── preprocess_data.py.log
│   ├── main_auto_evaluation.py.log
│   └── main_llm_evaluation.py.log
│
├── preprocess_data.py                ← Dataset Preprocessing Script
├── main_auto_evaluation.py           ← Auto-evaluation Runner
├── main_llm_evaluation.py            ← LLM Evaluation Runner
├── requirements.txt                  ← Consolidated Dependencies
├── README.md                         ← This file


### Module Descriptions

#### `config/` - Configuration Management
- Centralized configuration for all paths and settings
- Environment-based configuration (development/production)
- Helper methods for path management
- Dataset and metric definitions

#### `utils/` - Utility Modules
- **logger.py**: Professional logging system with file/console handlers
- **file_utils.py**: File I/O operations with error handling and validation

#### `auto_evaluation/` - Conventional Metrics Evaluation
- Implements 17+ evaluation metrics
- Auto-computes scores for all summaries
- Handles resume on failure (partial computation support)
- Correlation analysis with human judgments

#### `llm_evaluation/` - LLM-Based Evaluation
- Uses transformer models for advanced evaluation
- Multi-agent evaluation capability
- Summary generation and improvement
- Score extraction and aggregation

#### `multi_agent/` - Multi-Agent Framework
- Aggregates evaluation results from multiple LLM agents
- Prepares data for correlation analysis
- Combines scores from different evaluators

---

## 🔧 Usage

### 1. Dataset Preprocessing

```bash
# Preprocess all raw datasets
python preprocess_data.py

# Output: preprocessed files in input/eval_datasets/
# Log: logs/preprocess_data.py.log
```

**What it does:**
- Loads raw data from `datasets/` folder
- Applies dataset-specific transformations
- Creates `summary_sentences` column (tokenized)
- Saves to `input/eval_datasets/`

### 2. Auto-Evaluation (Conventional Metrics)

```bash
# Run auto-evaluation pipeline
python main_auto_evaluation.py

# Output: evaluation scores in output_auto_evaluation/
# Metrics: ROUGE, BERT, BLEU, METEOR, etc.
```

**Configuration (in main_auto_evaluation.py):**
```python
tasks_to_perform = ['auto-evaluation', 'correlation']

# Select which tasks to run:
# - 'auto-evaluation': Compute metrics
# - 'correlation': Analyze correlations
```

### 3. LLM-Based Evaluation

```bash
# Run LLM evaluation pipeline
python main_llm_evaluation.py

# Output: evaluation results in output_llm_evaluation/
# Uses multiple LLM evaluators
```

**Configuration (in main_llm_evaluation.py):**
```python
tasks_to_perform = [
    'generate-summary',        # Generate summaries using LLM
    'evaluate-summary',        # Evaluate with multiple LLMs
    'improve-evaluate-summary' # Improve and re-evaluate
]
```

### 4. Multi-Agent Aggregation

```bash
# Aggregate multi-agent evaluation results
python multi_agent/averaging_score.py

# Output: aggregated scores in output_auto_evaluation/
```

### 5. Correlation Analysis

```bash
# Analyze correlation between metrics and human scores
python multi_agent/prepare_correlation_multi_agent.py

# Output: correlation analysis in output_auto_evaluation/
```

---

## ⚙️ Configuration

### Using the Configuration System

```python
from config.config import Config

# Get preprocessed file path
arxiv_path = Config.get_input_file_path('arxiv')

# Get output file path
output_path = Config.get_output_file_path('results.xlsx', 'auto_eval')

# Ensure all directories exist
Config.ensure_directories_exist()

# Access metrics
metrics = Config.AUTO_EVAL_METRICS  # All 17 metrics

# Access LLM models
model = Config.DEFAULT_SUMMARY_MODEL
evaluators = Config.EVALUATION_MODELS
```

### Environment Variables

```bash
# Set environment (optional)
export LLM_RESUM_ENV=production  # or development (default)

# Set Hugging Face token
export HF_TOKEN=your_token_here

# Set OpenAI key (if using OpenAI models)
export OPENAI_API_KEY=your_key_here
```

### Logging Configuration

Logs are automatically generated in the `logs/` directory:

```bash
# View logs
tail -f logs/preprocess_data.py.log
tail -f logs/main_auto_evaluation.py.log
tail -f logs/main_llm_evaluation.py.log

# Check log level
# DEBUG: Detailed information
# INFO: General information
# WARNING: Warning messages
# ERROR: Error messages
```

---

## 📊 Datasets

The framework supports evaluation across 7 major datasets:

| Dataset | Type | Size | Format |
|---------|------|------|--------|
| **Arxiv** | Academic abstracts | ~6.5K | XLSX |
| **GovReport** | Government reports | ~19K | XLSX |
| **QAGS-CNN/DM** | News summaries | ~12.5K | CSV |
| **QAGS-XSum** | Extreme summaries | ~11.3K | CSV |
| **PatentSumEval** | Patent summaries | ~5K | XLSX |
| **SummEval** | Multi-model summaries | ~16.5K | CSV |
| **TLDR** | Reddit summaries | ~3.9K | CSV |

### Data Format

Each preprocessed dataset includes:

```python
{
    'article_content': str,          # Original document
    'summary': str,                  # Summary to evaluate
    'summary_sentences': list,       # Tokenized summary
    'human_*_score': float,          # Human evaluation scores
    'model': str                     # Model identifier
}
```

---

## 📈 Evaluation Metrics

### Conventional Auto-Evaluation Metrics (17 total)

- ROUGE-1, ROUGE-2, ROUGE-L
- BLEU
- METEOR
- CHRF
- BERT Score
- SummAC
- SummAQA
- BARTScore
- QA-based evaluation
- QUEST evaluation
- ROUGE Word Embedding
- FRE (Flesch Reading Ease)
- DCR 

### LLM-Based Metrics
- Coherence
- Consistency
- Fluency
- Relevance

---

## 🐛 Troubleshooting

### Common Issues

#### 1. Installation Issues

**Error:** `pip: command not found`
```bash
# Solution: Install Python 3.9+
# Verify: python --version
```

**Error:** `ModuleNotFoundError: No module named 'torch'`
```bash
# Solution: Install PyTorch separately
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

#### 2. Path Issues

**Error:** `FileNotFoundError: datasets not found`
```bash
# Solution: Run from project root
cd /path/to/LLM-ReSum
python preprocess_data.py
```

**Error:** `input/eval_datasets not found`
```bash
# Solution: Run preprocessing first
python preprocess_data.py
```

#### 3. Data Issues

**Error:** `Missing columns in dataset`
```python
# Solution: Check preprocessing
from utils.file_utils import validate_columns, load_data
df = load_data('input/eval_datasets/arxiv_data.xlsx')
validate_columns(df, ['article_content', 'summary'])
```

**Error:** `QAGS has no summary_sentences`
```bash
# Solution: This is now fixed in the new preprocessing
# Re-run: python preprocess_data.py
```

#### 4. GPU Issues

**Error:** `CUDA out of memory`
```bash
# Solution: Reduce batch size or use CPU
# In LLM config: reduce batch_size
# Or: export CUDA_VISIBLE_DEVICES=""
```

**Error:** `No GPU detected`
```python
# Solution: Check PyTorch installation
import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
```

#### 5. Logging Issues

**Error:** `Permission denied: logs/`
```bash
# Solution: Check directory permissions
chmod -R 755 logs/
```

**Error:** `Log file grows too large`
```bash
# Solution: Logs auto-rotate (10MB max with 5 backups)
# Or manually: rm logs/*.log
```

### Debug Mode

```python
# Enable debug logging
from utils.logger import setup_logger
logger = setup_logger(__name__, log_level='DEBUG')
logger.debug("Detailed debug information")
```

### Getting Help

1. Check `logs/` for detailed error messages
2. See `QUICK_REFERENCE.md` for common solutions
3. Review `CODE_REVIEW.md` for architectural details
4. Check `IMPLEMENTATION_SUMMARY.md` for recent changes

---

**Last Updated:** February 8, 2026  



