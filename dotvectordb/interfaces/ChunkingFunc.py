from abc import ABC, abstractmethod
from typing import List, Dict, Any
import os
import tiktoken
import traceback
from bisect import bisect_left, bisect_right

class ChunkingFunc(ABC):
    """Abstract base class for chunking functions.
    
    Ensures that implementations return a list of strings.
    """
    def __init__(self, Tokenizer: str = os.getenv("OPENAI_TOKENIZER", "gpt-4o")):
        self._tokenizer = tiktoken.encoding_for_model(Tokenizer)

    @abstractmethod
    def chunk(self, text: str) -> List[Dict[str, Any]]:
        """Chunk text into a list of dictionaries.
        
        Args:
            text: The input text to chunk.
            
        Returns:
            A list of string chunks.
        """
        pass

    def tokenize(self, text: str) -> list[int]:
        """Tokenizes the input text and returns a list of token IDs."""
        return self._tokenizer.encode(text)

    ############################################################
    #   Attach Source Boundaries to Chunks and Numbered Lines    #
    ############################################################
    def add_boundaries_to_chunks(self, text, chunks, boundaries):
        """Attach original-text boundary ranges to chunks and their numbered lines."""
        ordered = sorted(boundaries.items(), key=lambda item: item[1][0])
        starts = [span[0] for _, span in ordered]
        ends = [span[1] for _, span in ordered]
        for chunk in chunks:
            chunk_extra = chunk.setdefault("extra", {})
            line_extra = chunk.setdefault("numbered_line_extra", {})
            chunk_extra["boundaries"] = {}
            if not ordered:
                for number in chunk["numbered_lines"]:
                    line_extra.setdefault(number, {})["boundaries"] = {}
                continue
            start, end = chunk["char_start"], chunk["char_end"]
            chunk_extra.update(char_start=start, char_end=end)
            first = bisect_right(ends, start)
            last = bisect_left(starts, end)
            relevant = ordered[first:last]
            chunk_extra["boundaries"] = {
                number: {"start": max(start, left), "end": min(end, right)}
                for number, (left, right) in relevant
            }
            # Original text avoids offset drift when a token splits a Unicode character.
            position = start
            number = 0
            for line in text[start:end].splitlines(keepends=True):
                line_text = line.splitlines()[0]
                line_end = position + len(line_text)
                if line_text.strip():
                    number += 1
                    line_extra.setdefault(number, {})["boundaries"] = {
                        boundary: {"start": max(position, left), "end": min(line_end, right)}
                        for boundary, (left, right) in relevant
                        if left < line_end and right > position
                    }
                position += len(line)
        return chunks

    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """Make the chunking function callable.
        
        Args:
            text: The input text to chunk.
            
        Returns:
            A list of string chunks.
        """
        try:
            result = self.chunk(text)
            
            # Ensure result is a list of dictionaries
            if not isinstance(result, list):
                raise TypeError(f"chunk() must return a list, got {type(result)}")
            
            if not all(isinstance(chunk, dict) for chunk in result):
                raise TypeError("chunk() must return a list of dictionaries")
            
            return result
        except Exception as e:
            traceback.print_exc()
            raise RuntimeError(f"Error in the Chunking Function's interface in ChunkingFunc.py: {e}")
