from typing import List 
import logfire


def chunk_text(text:str , chunk_size : int = 1500) -> List[str]:
   with logfire.span("Chunking text of size" , text_length = {len(text)}):
     if not text.strip():
        return []
     
     # shift 2 line to create chunk
     paragraphs = text.split('\n\n') 
     chunks = []
     current_check = ""
   # each chunk ko iterate krega and agr koi chunk kam hua to usko add on kr lega 
   for p in paragraphs:
         if len(current_chunk) + len(p) < chunk_size:
           current_chunk += p + "\n\n"
         else:
            if current_chunk.strip():
               chunks.append(current_chunk.strip())
            current_chunk = p + "\n\n"
         
   if current_chunk.strip():
            chunks.append(current_chunk.strip())
            
            valid_chunks = [c for c in chunks if c.strip()]
            logfire.info(f"✅ Generated {len(valid_chunks)} chunks")
            return valid_chunks 
      