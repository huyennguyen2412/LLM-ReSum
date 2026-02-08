"""
Main script for auto-evaluation of summarization models.

This script performs:
1. Auto-evaluation: Compute evaluation metrics for summaries
2. Correlation: Analyze correlation between metrics and human scores
"""
import os
from config.config import Config
from auto_evaluation.prepare_correlation import RunCorrelation
from auto_evaluation.eval import AutoEvaluation
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Ensure directories exist
Config.ensure_directories_exist()

tasks_to_perform = ['auto-evaluation', 'correlation']

for task in tasks_to_perform:
    if task == "auto-evaluation":
        logger.info("Starting auto-evaluation pipeline...")
        
        # Define evaluation metrics
        evaluations_to_perform = Config.AUTO_EVAL_METRICS
        
        # Define input files using Config
        input_file_paths = [
            str(Config.get_input_file_path('arxiv')),
            str(Config.get_input_file_path('gov_report')),
            str(Config.get_input_file_path('qags_cnn_dm')),
            str(Config.get_input_file_path('qags_x_sum')),
            str(Config.get_input_file_path('summ_eval')),
            str(Config.get_input_file_path('tldr')),
            str(Config.get_input_file_path('patent'))
        ]
        
        article_column = 'article_content'
        summary_columns = ['summary']
        
        auto_eval_runner = AutoEvaluation(
            input_file_paths=input_file_paths,
            article_column=article_column,
            summary_columns=summary_columns
        )
        auto_eval_runner.run_auto_evaluation(evaluations_to_perform)
        logger.info("Auto-evaluation completed successfully!")

    elif task == 'correlation':
        logger.info("Starting correlation analysis...")
        
        input_file_paths = [r"output_auto_evaluation/merged_patent_sum_eval_data.xlsx"]
        evaluators = ['human']
        metrics_to_compare = ['human_vs_llm_eval', 'human_vs_auto_eval', 'all']
        human_metrices = ['accuracy', 'overall', 'coverage', 'clarity']
        correlation_methods = ['pearson', 'kendall', 'spearman']
        model_column = 'model'
        
        correlation_runner = RunCorrelation(
            input_file_paths=input_file_paths,
            evaluators=evaluators,
            model_column=model_column,
            correlation_methods=correlation_methods,
            metrics_to_compare=metrics_to_compare,
            human_metrices=human_metrices,
            agg_human_metrices=False,
            group_by_model=False
        )
        
        correlation_runner.run_all_correlations()
        logger.info("Correlation analysis completed successfully!")
    
    else:
        logger.warning(f"Unknown task: {task}")

logger.info("All tasks completed!")