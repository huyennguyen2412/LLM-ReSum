"""
Auto-evaluation pipeline for summarization models.

Computes various evaluation metrics (ROUGE, BERT, etc.) for generated summaries.
"""
import pandas as pd
import ast
import os
from pathlib import Path
from typing import List, Dict, Union

from config.config import Config
from utils.logger import setup_logger
from utils.file_utils import load_data, save_data

from evaluation_metrices.rouge import RougeScore
from evaluation_metrices.bert import BertScore
from evaluation_metrices.summa_c import SummaCScore
from evaluation_metrices.summa_qa import SummaQAScore
from evaluation_metrices.chrf import CHRFScore
from evaluation_metrices.meteor import MeteorScore
from evaluation_metrices.blanc import BlancScore
from evaluation_metrices.rouge_we import RougeWeScore
from evaluation_metrices.bart import BartScore
from evaluation_metrices.qa_eval import QAEvalScore
from evaluation_metrices.quest_eval import QuestEvalScore
from evaluation_metrices.bleu import BleuScore
from evaluation_metrices.fre import FreScore
from evaluation_metrices.dcr import DcrScore

logger = setup_logger(__name__)


class AutoEvaluation:
    """
    Auto-evaluation pipeline for summarization models.
    
    Computes multiple evaluation metrics for generated summaries.
    """
    
    def __init__(
        self,
        input_file_paths: List[Union[str, Path]],
        article_column: str,
        summary_columns: List[str]
    ):
        """
        Initialize AutoEvaluation pipeline.
        
        Args:
            input_file_paths: List of input file paths
            article_column: Name of article/reference column
            summary_columns: List of summary column names to evaluate
        
        Raises:
            ValueError: If parameters are invalid
        """
        self.input_file_paths = [str(p) for p in input_file_paths]
        self.summary_columns = summary_columns
        self.article_column = article_column
        self.input_data = None
        
        # Metric class mapping
        self.class_dict: Dict[str, type] = {
            'rouge_score': RougeScore,
            'bert_score': BertScore,
            'summa_c_scores': SummaCScore,
            'summa_qa_scores': SummaQAScore,
            'chrf_score': CHRFScore,
            'meteor_score': MeteorScore,
            'blanc_score': BlancScore,
            'rouge_we_score': RougeWeScore,
            'bart_score': BartScore,
            'qa_eval': QAEvalScore,
            'quest_eval': QuestEvalScore,
            'bleu_score': BleuScore,
            'fre_score': FreScore,
            'dcr_score': DcrScore
        }
        
        logger.info(f"Initialized AutoEvaluation with {len(input_file_paths)} files")

    def run_auto_evaluation(self, evaluations_to_perform: List[str]) -> None:
        """
        Run auto-evaluation pipeline on input files.
        
        Args:
            evaluations_to_perform: List of metric names to compute
        
        Raises:
            ValueError: If unknown metric is requested
            RuntimeError: If evaluation fails
        """
        logger.info(f"Starting auto-evaluation with metrics: {evaluations_to_perform}")
        
        for input_file_path in self.input_file_paths:
            logger.info(f"Processing: {input_file_path}")
            
            try:
                # Load data
                self.input_data = load_data(input_file_path)
                
                # Determine output path
                output_file_name = Path(input_file_path).name
                output_file_path = str(Config.OUTPUT_AUTO_EVAL_DIR / output_file_name)
                
                # Process each summary column
                for summary_column in self.summary_columns:
                    logger.debug(f"Processing summary column: {summary_column}")
                    
                    # Clean summary column (handle NaN values)
                    self.input_data[summary_column] = self.input_data[summary_column].apply(
                        lambda x: '' if pd.isna(x) else x
                    )
                    
                    # Compute each metric
                    for metric_name in evaluations_to_perform:
                        logger.debug(f"Computing metric: {metric_name}")
                        
                        if metric_name not in self.class_dict:
                            error_msg = f"Unknown metric: {metric_name}"
                            logger.error(error_msg)
                            raise ValueError(error_msg)
                        
                        try:
                            metric_class = self.class_dict[metric_name]
                            metric_instance = metric_class(
                                self.input_data,
                                summary_column=summary_column,
                                article_column=self.article_column,
                                output_file_path=output_file_path
                            )
                            self.input_data = metric_instance.get_score()
                            logger.debug(f"Columns after {metric_name}: {list(self.input_data.columns)}")
                        except Exception as e:
                            logger.error(f"Error computing {metric_name}: {str(e)}", exc_info=True)
                            raise
                
                # Save results
                save_data(self.input_data, output_file_path)
                logger.info(f"Completed processing {input_file_path}")
            
            except Exception as e:
                logger.error(f"Error processing {input_file_path}: {str(e)}", exc_info=True)
                raise
        
        logger.info("Auto-evaluation completed successfully!")