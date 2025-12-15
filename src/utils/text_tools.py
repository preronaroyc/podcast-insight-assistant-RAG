import logging
import sys
from pathlib import Path
from typing import List
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.domain.models import Transcript, Chunk
from config.settings import settings

logger = logging.getLogger(__name__)

class TextProcessor:
    def __init__(self, chunk_size: int = settings.CHUNK_SIZE, overlap: int = settings.CHUNK_OVERLAP):
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            length_function=self._count_tokens,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        logger.info(f"Initialized TextProcessor with size={chunk_size}, overlap={overlap}")

    def _count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    # Splits a transcript into managed chunks
    def chunk_transcript(self, transcript: Transcript) -> List[Chunk]:
        
        try:
            docs = self.splitter.create_documents([transcript.full_text])
            chunks = []
            
            current_idx = 0 
            
            for i, doc in enumerate(docs):
                content = doc.page_content
                # Approximate finding of start index
                start = transcript.full_text.find(content, current_idx)
                if start == -1: 
                    start = current_idx
                end = start + len(content)
                current_idx = start # Move cursor forward
                
                chunks.append(Chunk(
                    chunk_id=f"{transcript.id}_{i}",
                    transcript_id=transcript.id,
                    original_text=content,
                    token_count=self._count_tokens(content),
                    start_char_idx=start,
                    end_char_idx=end
                ))
            
            logger.debug(f"Split transcript {transcript.id} into {len(chunks)} chunks.")
            return chunks
        except Exception as e:
            logger.error(f"Failed to chunk transcript {transcript.id}: {e}")
            raise