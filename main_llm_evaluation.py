"""
Main script for LLM-based evaluation of summarization models.

This script performs:
1. Generate-summary: Generate summaries using LLM
2. Evaluate-summary: Evaluate summaries using multiple LLM evaluators
3. Improve-evaluate-summary: Improve summaries based on evaluation feedback
4. Multi-agent-evaluation: Aggregate evaluation results from multiple agents
"""
import os
from config.config import Config
from llm_evaluation.generate_summary import GenSummary
from llm_evaluation.llm_evaluation import EvaluateSummary
from llm_evaluation.final_summary import ImproveSummary
from utils.logger import setup_logger

logger = setup_logger(__name__)

# Ensure directories exist
Config.ensure_directories_exist()

tasks_to_perform = ['generate-summary', 'evaluate-summary', 'improve-evaluate-summary', 'multi-agent-evaluation']

for task in tasks_to_perform:
    if task == 'generate-summary':
        logger.info("Starting summary generation...")
        
        input_file_paths = [
            str(Config.get_input_file_path('arxiv')),
            str(Config.get_input_file_path('gov_report')),
            str(Config.get_input_file_path('patent')),
            str(Config.get_input_file_path('qags_cnn_dm')),
            str(Config.get_input_file_path('qags_x_sum')),
            str(Config.get_input_file_path('summ_eval')),
            str(Config.get_input_file_path('tldr'))
        ]
        
        model_id = Config.DEFAULT_SUMMARY_MODEL
        article_column = 'article_content'
        
        summary_generator = GenSummary(
            input_file_paths,
            model_id=model_id,
            article_column=article_column
        )
        
        summary_generator.generate_summaries()
        logger.info("Summary generation completed!")
    
    elif task == 'evaluate-summary':
        logger.info("Starting summary evaluation...")
        
        input_file_paths = [
            str(Config.OUTPUT_LLM_SUMMARY_DIR / 'arxiv_data.xlsx'),
            str(Config.OUTPUT_LLM_SUMMARY_DIR / 'gov_report_data.xlsx'),
            str(Config.OUTPUT_LLM_SUMMARY_DIR / 'patent_sum_eval_data.xlsx'),
            str(Config.OUTPUT_LLM_SUMMARY_DIR / 'qags_cnn_dm_data.csv'),
            str(Config.OUTPUT_LLM_SUMMARY_DIR / 'qags_x_sum_data.csv'),
            str(Config.OUTPUT_LLM_SUMMARY_DIR / 'summ_eval_data.csv'),
            str(Config.OUTPUT_LLM_SUMMARY_DIR / 'tldr_data.xlsx')
        ]
        
        model_ids = Config.EVALUATION_MODELS
        article_column = 'article_content'
        summary_columns = ['llm_summary']
        summary_sentence_column = 'summary_sentences'
        
        summary_evaluator = EvaluateSummary(
            input_file_paths,
            article_column=article_column,
            summary_columns=summary_columns,
            summary_sentence_column=summary_sentence_column,
            levels='summary-level',
            model_ids=model_ids
        )
        
        summary_evaluator.evaluate_summaries()
        logger.info("Summary evaluation completed!")
    
    elif task == 'improve-evaluate-summary':
        logger.info("Starting improved summary generation and evaluation...")
        
        input_file_paths = [
            str(Config.OUTPUT_LLM_EVAL_DIR / 'arxiv_data.xlsx'),
            str(Config.OUTPUT_LLM_EVAL_DIR / 'gov_report_data.xlsx'),
            str(Config.OUTPUT_LLM_EVAL_DIR / 'patent_sum_eval_data.xlsx'),
            str(Config.OUTPUT_LLM_EVAL_DIR / 'qags_cnn_dm_data.csv'),
            str(Config.OUTPUT_LLM_EVAL_DIR / 'qags_x_sum_data.csv'),
            str(Config.OUTPUT_LLM_EVAL_DIR / 'summ_eval_data.csv'),
            str(Config.OUTPUT_LLM_EVAL_DIR / 'tldr_data.xlsx')
        ]
        
        model_id = Config.DEFAULT_SUMMARY_MODEL
        article_column = 'article_content'
        summary_column = 'llm_summary'
        explanation_column = summary_column + '_' + 'explanation'
        metric_to_compare = 'overall'
        
        summary_generator = ImproveSummary(
            input_file_paths,
            model_id=model_id,
            article_column=article_column,
            summary_column=summary_column,
            explanation_column=explanation_column,
            metric_to_compare=metric_to_compare,
            output_dir='output_multi_model'
        )
        
        summary_generator.improve_summaries()

        improved_summary_file_path = [
            str(Config.OUTPUT_IMPROVED_LLM_SUMMARY_DIR / os.path.split(file)[1])
            for file in input_file_paths
        ]
        
        model_ids = [Config.DEFAULT_SUMMARY_MODEL]
        
        summary_evaluator = EvaluateSummary(
            improved_summary_file_path,
            article_column=article_column,
            summary_columns=['improved_llm_summary'],
            is_improved=True,
            model_ids=model_ids
        )
        
        summary_evaluator.evaluate_summaries()
