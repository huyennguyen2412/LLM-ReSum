"""
Preprocess raw datasets for evaluation.

This script loads raw datasets from the datasets/ folder, applies necessary
transformations (column renaming, score aggregation, etc.), and saves
preprocessed data to input/eval_datasets/.
"""
import numpy as np
import pandas as pd
import ast
import nltk
from nltk.tokenize import sent_tokenize
from pathlib import Path
from typing import List

from config.config import Config
from utils.logger import setup_logger
from utils.file_utils import load_data, save_data, validate_columns

nltk.download('punkt')
logger = setup_logger(__name__)

# Ensure directories exist
Config.ensure_directories_exist()

logger.info("Starting dataset preprocessing...")

for file in Config.DATASETS_DIR.iterdir():
    if file.is_dir():
        continue
    
    logger.info(f"Processing file: {file.name}")
    
    try:
        if file.name == 'arxiv_data.xlsx' or file.name == 'gov_report_data.xlsx':
            logger.debug(f"Processing academic dataset: {file.name}")
            data = load_data(file)
            human_metrices = ['relevance_score', 'factual_score']
            for metric in human_metrices:
                data[f'human_{metric}'] = data[[col for col in data.columns if any(col.endswith(suffix.split('_')[0]+'_score') for suffix in [metric])]].mean(axis=1)
        
            # Create summary_sentences column
            data['summary_sentences'] = data['summary'].apply(lambda x: sent_tokenize(x) if isinstance(x, str) else None)
            columns_order = ['model', 'article_content', 'summary_sentences', 'summary', 'human_relevance_score', 'human_factual_score']
            
            data = data[columns_order]
            output_path = Config.INPUT_DIR / file.name
            save_data(data, output_path)
        
        elif file.name == 'patent_sum_eval_data.xlsx':
            logger.debug("Processing patent dataset")
            data = load_data(file)
            data['article_content'] = data['abstract'] + data['claims']
            model_mapping = {
                                'summary_1': 'hupd-t5-base',
                                'summary_2': 'xl_net',
                                'summary_3': 'bart',
                                'summary_4': 'long-t5-tglobal-base-16384-book-summary-2',
                                'summary_5': 'gpt35'
                            }
            columns_rename_dict = {
                col: model_mapping['_'.join(col.split('_')[1:])] + '_' + col.split('_')[0]
                for col in data.columns if 'summary' in col.split('_')
            }

            columns_rename_dict.update({
                col: col+'_summary'
                for col in data.columns if col in model_mapping.values()
            })

            data = data.rename(columns=columns_rename_dict)
            
            evaluators = ['bart', 'gpt35', 'hupd-t5-base', 'long-t5-tglobal-base-16384-book-summary-2', 'xl_net']
            human_metrices = ['accuracy', 'overall', 'coverage', 'clarity']  # Fixed typo: 'overal' -> 'overall'

            data.columns = [
                                col + '_score' if any(metric in col for metric in ['_accuracy', '_overall', '_coverage', '_clarity']) else col
                                for col in data.columns
                            ]

            columns_order = ['article_content', 'bart_summary', 'gpt35_summary', 'hupd-t5-base_summary', 
                            'long-t5-tglobal-base-16384-book-summary-2_summary', 'xl_net_summary', 'hupd-t5-base_accuracy_score', 
                            'xl_net_accuracy_score', 'bart_accuracy_score', 'long-t5-tglobal-base-16384-book-summary-2_accuracy_score',
                            'gpt35_accuracy_score', 'hupd-t5-base_overall_score', 'xl_net_overall_score', 'bart_overall_score',
                            'long-t5-tglobal-base-16384-book-summary-2_overall_score', 'gpt35_overall_score', 
                            'hupd-t5-base_coverage_score', 'xl_net_coverage_score', 'bart_coverage_score',
                            'long-t5-tglobal-base-16384-book-summary-2_coverage_score', 'gpt35_coverage_score', 
                            'hupd-t5-base_clarity_score', 'xl_net_clarity_score', 'bart_clarity_score',
                            'long-t5-tglobal-base-16384-book-summary-2_clarity_score', 'gpt35_clarity_score']
            
            data = data[columns_order]
            output_path = Config.INPUT_DIR / file.name
            save_data(data, output_path)

        elif file.name == 'qags_cnn_dm_data.csv' or file.name == 'qags_x_sum_data.csv':
            logger.debug(f"Processing QAGS dataset: {file.name}")
            
            def average_consecutive(lst, window_size=3):
                """Average consecutive elements in list."""
                return [sum(lst[i:i + window_size]) / window_size for i in range(0, len(lst), window_size)]
            
            data = load_data(file)
            data = data.rename(columns={'article': 'article_content', 'concatenated_summary': 'summary'})
            data['human_factual_consistency_score_sentence_level'] = data['responses'].apply(ast.literal_eval).apply(lambda x: [1 if i == 'yes' else 0 for i in x]).apply(lambda x: average_consecutive(x))
           
            data['human_factual_consistency_score'] = data['human_factual_consistency_score_sentence_level'].apply(lambda x: np.mean(x))

            # FIX: Add missing summary_sentences column
            data['summary_sentences'] = data['summary'].apply(lambda x: sent_tokenize(x) if isinstance(x, str) else None)

            columns_order = ['article_content', 'summary_sentences', 'summary', 'human_factual_consistency_score_sentence_level', 'human_factual_consistency_score']

            data = data[columns_order]
            output_path = Config.INPUT_DIR / file.name
            save_data(data, output_path)

        elif file.name == 'tldr_data.csv':
            logger.debug("Processing TLDR dataset")
            data = load_data(file).reset_index(drop=True)
            data = data.rename(columns={'article': 'article_content', 'abstract': 'summary'})

            data['human_score'] = data['human_score'].apply(ast.literal_eval)
            data[['human_overall_score', 'human_accuracy_score', 'human_coverage_score', 'human_coherence_score', 'human_compatible_score']] = pd.json_normalize(data['human_score'])

            columns_order = ['article_content', 'summary', 'human_overall_score', 'human_accuracy_score', 'human_coverage_score', 'human_coherence_score']
            
            data = data[columns_order]
            output_path = Config.INPUT_DIR / 'tldr_data.xlsx'
            save_data(data, output_path)
        
        elif file.name == 'summ_eval_data.csv':
            logger.debug("Processing SummEval dataset")
            data = load_data(file)
            data = data.rename(columns={'model_id': 'model', 'article': 'article_content', 'decoded': 'summary'})

            data['avg_expert_annotations'] = data['avg_expert_annotations'].apply(ast.literal_eval)
            data[['avg_expert_coherence_score', 'avg_expert_consistency_score', 'avg_expert_fluency_score', 'avg_expert_relevance_score']] = pd.json_normalize(data['avg_expert_annotations'])
            data['avg_turker_annotations'] = data['avg_turker_annotations'].apply(ast.literal_eval)
            data[['avg_turker_coherence_score', 'avg_turker_consistency_score', 'avg_turker_fluency_score', 'avg_turker_relevance_score']] = pd.json_normalize(data['avg_turker_annotations'])
                
            columns_order = ['model', 'article_content', 'summary', 'avg_expert_coherence_score', 'avg_expert_consistency_score',
                            'avg_expert_fluency_score', 'avg_expert_relevance_score', 'avg_turker_coherence_score', 
                            'avg_turker_consistency_score', 'avg_turker_fluency_score', 'avg_turker_relevance_score']
            
            data = data[columns_order]
            output_path = Config.INPUT_DIR / file.name
            save_data(data, output_path)
        
        else:
            logger.debug(f"Skipping unknown file: {file.name}")
    
    except Exception as e:
        logger.error(f"Error processing {file.name}: {str(e)}", exc_info=True)
        raise

logger.info("Dataset preprocessing completed successfully!")