import logging
import time
import sys
from pathlib import Path
import google.generativeai as genai
from typing import List
from tqdm import tqdm
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.domain.models import Transcript, Chunk, ContextualizedChunk
from config.settings import settings

logger = logging.getLogger(__name__)

class ContextGenerator:
    def __init__(self):
        genai.configure(api_key=settings.GEMINI_API_KEY)
        self.model = genai.GenerativeModel(settings.GENERATION_MODEL)
        logger.info(f"Initialized ContextGenerator with model={settings.GENERATION_MODEL}")

    @retry(
        stop=stop_after_attempt(settings.MAX_RETRIES),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(Exception)
    )
    # Generates context for a single chunk with retry logic
    def _generate_single_context(self, transcript: Transcript, chunk: Chunk) -> str:
        
        prompt = f"""
        <document>
        {transcript.full_text}
        </document>
        
        Here is the chunk we want to situate within the whole document
        <chunk>
        {chunk.original_text}
        </chunk>

        Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk.
        The transcript is from an interview with {transcript.guest} titled "{transcript.title}".
        Answer only with the succinct context and nothing else.
        """
        
        response = self.model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                candidate_count=1,
                max_output_tokens=300,
                temperature=0.0
            )
        )
        return response.text.strip()
    # Process a full transcript's chunks
    def process_transcript(self, transcript: Transcript, chunks: List[Chunk]) -> List[ContextualizedChunk]:
        
        processed_chunks = []
        logger.info(f"Generating context for {len(chunks)} chunks for '{transcript.title}'")
        
        for chunk in tqdm(chunks, desc=f"Ctx: {transcript.guest}"):
            try:
                context = self._generate_single_context(transcript, chunk)
                
                c_chunk = ContextualizedChunk(
                    **chunk.model_dump(),
                    context=context,
                    metadata={"title": transcript.title, "guest": transcript.guest}
                )
                c_chunk.prepare_for_storage()
                processed_chunks.append(c_chunk)
                
                # Basic rate limit courtesy
                time.sleep(0.5)
                
            except Exception as e:
                logger.error(f"Failed to generate context for chunk {chunk.chunk_id}: {e}")
                # Fallback: Empty context is better than crashing
                c_chunk = ContextualizedChunk(
                    **chunk.model_dump(), 
                    context="",
                    metadata={"title": transcript.title, "guest": transcript.guest}
                )
                c_chunk.prepare_for_storage()
                processed_chunks.append(c_chunk)

        return processed_chunks