"""
File utilities for LLM-ReSum project.
"""
import os
import pandas as pd
from pathlib import Path
from typing import Union
from utils.logger import setup_logger

logger = setup_logger(__name__)


def load_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load data from CSV or Excel file with error handling.
    
    Args:
        file_path: Path to CSV or Excel file
    
    Returns:
        Loaded DataFrame
    
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file format is not supported
        RuntimeError: If file cannot be read
    """
    file_path = Path(file_path)
    
    # Check if file exists
    if not file_path.exists():
        error_msg = f"Dataset not found: {file_path}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)
    
    try:
        if file_path.suffix == '.xlsx':
            logger.info(f"Loading Excel file: {file_path}")
            return pd.read_excel(file_path)
        elif file_path.suffix == '.csv':
            logger.info(f"Loading CSV file: {file_path}")
            return pd.read_csv(file_path)
        else:
            error_msg = f"Unsupported file format: {file_path.suffix}"
            logger.error(error_msg)
            raise ValueError(error_msg)
    except Exception as e:
        error_msg = f"Failed to load {file_path}: {str(e)}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)


def save_data(
    df: pd.DataFrame,
    file_path: Union[str, Path],
    index: bool = False
) -> None:
    """
    Save DataFrame to CSV or Excel file.
    
    Args:
        df: DataFrame to save
        file_path: Output file path
        index: Whether to save index
    
    Raises:
        ValueError: If file format is not supported
        RuntimeError: If file cannot be written
    """
    file_path = Path(file_path)
    
    # Create parent directory if it doesn't exist
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        if file_path.suffix == '.xlsx':
            logger.info(f"Saving to Excel: {file_path}")
            df.to_excel(file_path, index=index)
        elif file_path.suffix == '.csv':
            logger.info(f"Saving to CSV: {file_path}")
            df.to_csv(file_path, index=index)
        else:
            error_msg = f"Unsupported file format: {file_path.suffix}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        logger.info(f"Successfully saved {len(df)} rows to {file_path}")
    except Exception as e:
        error_msg = f"Failed to save {file_path}: {str(e)}"
        logger.error(error_msg)
        raise RuntimeError(error_msg)


def validate_columns(
    df: pd.DataFrame,
    required_columns: list,
    file_name: str = "data"
) -> None:
    """
    Validate that required columns exist in DataFrame.
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        file_name: Name of file/dataset for logging
    
    Raises:
        ValueError: If required columns are missing
    """
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        error_msg = f"{file_name}: Missing columns {missing_columns}. Available: {list(df.columns)}"
        logger.error(error_msg)
        raise ValueError(error_msg)
    
    logger.info(f"{file_name}: All required columns present")
