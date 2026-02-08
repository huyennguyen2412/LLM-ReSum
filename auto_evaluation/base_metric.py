"""
Base class for evaluation metrics in auto-evaluation pipeline.
Provides common functionality for all metric implementations.
"""
import pandas as pd
from typing import Optional
from pathlib import Path
from utils.logger import setup_logger

logger = setup_logger(__name__)


class BaseMetric:
    """
    Base class for all evaluation metrics.
    
    Provides common initialization, validation, and utility methods
    for metric calculators.
    """
    
    def __init__(
        self,
        df: pd.DataFrame,
        summary_column: str = 'summary',
        article_column: str = 'article',
        output_file_path: str = "output/scores.csv"
    ):
        """
        Initialize base metric calculator.
        
        Args:
            df: Input DataFrame
            summary_column: Name of summary column
            article_column: Name of article/reference column
            output_file_path: Path to save output
        
        Raises:
            ValueError: If required columns are missing
        """
        self.df = df
        self.summary_column = summary_column
        self.article_column = article_column
        self.output_file_path = output_file_path
        self.count = 0
        
        # Validate columns exist
        self._validate_columns()
        
        logger.info(f"Initialized {self.__class__.__name__} with {len(df)} rows")
    
    def _validate_columns(self) -> None:
        """
        Validate that required columns exist in DataFrame.
        
        Raises:
            ValueError: If required columns are missing
        """
        missing_columns = []
        
        if self.summary_column not in self.df.columns:
            missing_columns.append(self.summary_column)
        
        if self.article_column not in self.df.columns:
            missing_columns.append(self.article_column)
        
        if missing_columns:
            error_msg = (
                f"Missing columns: {missing_columns}\n"
                f"Available columns: {list(self.df.columns)}"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)
    
    def _check_output_column_exists(self, column_name: str) -> bool:
        """
        Check if output column already has values (for resumable computation).
        
        Args:
            column_name: Name of column to check
        
        Returns:
            True if column exists and has non-null values, False otherwise
        """
        if column_name not in self.df.columns:
            return False
        
        has_values = not self.df[column_name].isna().all()
        if has_values:
            null_count = self.df[column_name].isna().sum()
            logger.info(
                f"Column '{column_name}' exists with {null_count} missing values. "
                f"Will only compute for missing values."
            )
        return has_values
    
    def _get_rows_to_process(self, output_column: str) -> pd.DataFrame:
        """
        Get rows that need processing (either all rows or only those with missing output).
        
        Args:
            output_column: Column to check for existing values
        
        Returns:
            DataFrame with rows to process
        """
        if self._check_output_column_exists(output_column):
            rows_to_process = self.df[self.df[output_column].isna()].copy()
        else:
            rows_to_process = self.df.copy()
        
        logger.info(f"Processing {len(rows_to_process)} rows for column '{output_column}'")
        return rows_to_process
    
    def _safe_get_text(self, value) -> str:
        """
        Safely extract text value, converting to empty string if null.
        
        Args:
            value: Value to convert
        
        Returns:
            String value or empty string if null
        """
        if pd.isna(value):
            return ''
        return str(value)
    
    def _create_output_directory(self) -> Path:
        """
        Create output directory if it doesn't exist.
        
        Returns:
            Path to output directory
        """
        output_path = Path(self.output_file_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path
    
    def get_score(self) -> pd.DataFrame:
        """
        Calculate scores. Must be implemented by subclasses.
        
        Returns:
            DataFrame with computed scores
        
        Raises:
            NotImplementedError: If not implemented in subclass
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement get_score() method"
        )
