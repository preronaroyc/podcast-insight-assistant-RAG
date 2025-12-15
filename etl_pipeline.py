import pandas as pd
import logging
import sys
from typing import List

from config.settings import settings
from src.domain.models import Transcript
from src.utils.text_tools import TextProcessor
from src.services.context_generator import ContextGenerator
from src.storage.vector_store import VectorStoreService

# Configure logger for script execution
logger = logging.getLogger("ETL_Pipeline")

# Loads and validates raw CSV data
def load_transcripts() -> List[Transcript]:
    
    if not settings.RAW_DATA_PATH.exists():
        logger.error(f"File not found: {settings.RAW_DATA_PATH}")
        sys.exit(1)
        
    df = pd.read_csv(settings.RAW_DATA_PATH)
    required_cols = {'id', 'guest', 'title', 'text'}
    
    if not required_cols.issubset(df.columns):
        logger.error(f"CSV missing required columns. Found: {df.columns}")
        sys.exit(1)
        
    transcripts = [
        Transcript(
            id=str(row['id']),
            guest=str(row['guest']),
            title=str(row['title']),
            full_text=str(row['text'])
        ) for _, row in df.iterrows()
    ]
    logger.info(f"Loaded {len(transcripts)} transcripts.")
    return transcripts

def run_etl():
    logger.info("Starting ETL Pipeline...")
    
    # Initialize Services
    text_processor = TextProcessor()
    context_generator = ContextGenerator()
    vector_store = VectorStoreService(reset=True) # Warning: Resets DB
    
    # Check for Processed Cache
    all_chunks = []
    
    if settings.PROCESSED_DATA_PATH.exists():
        logger.info("Found processed parquet file. Loading from cache...")
        df = pd.read_parquet(settings.PROCESSED_DATA_PATH)
        # Logic to hydrate objects from dataframe would go here
        # For this example, we assume we want to re-process or handle cache loading logic
        # strictly if the file is valid
        pass

    # Processing Loop
    transcripts = load_transcripts()
    
    for transcript in transcripts:
        logger.info(f"Processing: {transcript.title}")
        
        # Chunking
        raw_chunks = text_processor.chunk_transcript(transcript)
        
        # Contextualization
        contextualized_chunks = context_generator.process_transcript(transcript, raw_chunks)
        all_chunks.extend(contextualized_chunks)
        
        # Incremental Indexing
        vector_store.upsert_chunks(contextualized_chunks)

    # Save Backup
    if all_chunks:
        logger.info(f"Saving {len(all_chunks)} processed chunks to {settings.PROCESSED_DATA_PATH}")
        df_out = pd.DataFrame([c.model_dump() for c in all_chunks])
        df_out.to_parquet(settings.PROCESSED_DATA_PATH)
        
    logger.info("ETL Pipeline Completed Successfully.")

if __name__ == "__main__":
    run_etl()