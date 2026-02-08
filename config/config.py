"""
Configuration management for LLM-ReSum project.
Centralized configuration for paths and settings.
"""
import os
from pathlib import Path

class Config:
    """Base configuration class for the project."""
    
    # Base directories
    BASE_DIR = Path(__file__).parent.parent
    
    # Data directories
    DATASETS_DIR = BASE_DIR / "datasets"
    INPUT_DIR = BASE_DIR / "input" / "eval_datasets"
    
    # Output directories
    OUTPUT_AUTO_EVAL_DIR = BASE_DIR / "output_auto_evaluation"
    OUTPUT_LLM_SUMMARY_DIR = BASE_DIR / "output_llm_summary"
    OUTPUT_LLM_EVAL_DIR = BASE_DIR / "output_llm_evaluation"
    OUTPUT_IMPROVED_LLM_SUMMARY_DIR = BASE_DIR / "output_improved_llm_summary"
    
    # Multi-agent directories
    MULTI_AGENT_DIR = BASE_DIR / "multi_agent"
    
    # Log directory
    LOG_DIR = BASE_DIR / "logs"
    
    # Dataset file names
    DATASET_FILES = {
        'arxiv': 'arxiv_data.xlsx',
        'gov_report': 'gov_report_data.xlsx',
        'qags_cnn_dm': 'qags_cnn_dm_data.csv',
        'qags_x_sum': 'qags_x_sum_data.csv',
        'patent': 'patent_sum_eval_data.xlsx',
        'summ_eval': 'summ_eval_data.csv',
        'tldr': 'tldr_data.csv'
    }
    
    # Auto-evaluation metrics
    AUTO_EVAL_METRICS = [
        'rouge_score', 'bert_score', 'summa_c_scores', 'summa_qa_scores',
        'chrf_score', 'meteor_score', 'blanc_score', 'rouge_we_score',
        'supert_score', 'bart_score', 'mover_score', 'qa_eval',
        'quest_eval', 'feqa', 'bleu_score', 'fre_score', 'dcr_score'
    ]
    
    # LLM models
    DEFAULT_SUMMARY_MODEL = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    EVALUATION_MODELS = [
        "mistralai/Mistral-7B-v0.1",
        "NousResearch/Hermes-2-Theta-Llama-3-8B",
        "microsoft/phi-4",
        "arcee-ai/Arcee-Nova",
        "Qwen/Qwen2-7B-Instruct",
        "allenai/Llama-3.1-Tulu-3-8B"
    ]
    
    @classmethod
    def ensure_directories_exist(cls):
        """Create all required directories if they don't exist."""
        directories = [
            cls.INPUT_DIR,
            cls.OUTPUT_AUTO_EVAL_DIR,
            cls.OUTPUT_LLM_SUMMARY_DIR,
            cls.OUTPUT_LLM_EVAL_DIR,
            cls.OUTPUT_IMPROVED_LLM_SUMMARY_DIR,
            cls.LOG_DIR
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def get_input_file_path(cls, dataset_name: str) -> Path:
        """Get the preprocessed input file path for a dataset."""
        if dataset_name not in cls.DATASET_FILES:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        return cls.INPUT_DIR / cls.DATASET_FILES[dataset_name]
    
    @classmethod
    def get_raw_file_path(cls, dataset_name: str) -> Path:
        """Get the raw dataset file path."""
        if dataset_name not in cls.DATASET_FILES:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        return cls.DATASETS_DIR / cls.DATASET_FILES[dataset_name]
    
    @classmethod
    def get_output_file_path(cls, filename: str, pipeline: str = 'auto_eval') -> Path:
        """Get output file path based on pipeline type."""
        pipeline_map = {
            'auto_eval': cls.OUTPUT_AUTO_EVAL_DIR,
            'llm_summary': cls.OUTPUT_LLM_SUMMARY_DIR,
            'llm_eval': cls.OUTPUT_LLM_EVAL_DIR,
            'improved_llm': cls.OUTPUT_IMPROVED_LLM_SUMMARY_DIR
        }
        if pipeline not in pipeline_map:
            raise ValueError(f"Unknown pipeline: {pipeline}")
        return pipeline_map[pipeline] / filename


class DevelopmentConfig(Config):
    """Development environment configuration."""
    DEBUG = True
    LOG_LEVEL = "DEBUG"


class ProductionConfig(Config):
    """Production environment configuration."""
    DEBUG = False
    LOG_LEVEL = "WARNING"


def get_config(env: str = None) -> Config:
    """Get configuration based on environment."""
    if env is None:
        env = os.getenv("LLM_RESUM_ENV", "development")
    
    if env == "production":
        return ProductionConfig()
    return DevelopmentConfig()
