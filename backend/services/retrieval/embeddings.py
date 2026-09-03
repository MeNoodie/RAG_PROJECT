import os 
import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from backend.config import settings
from langchain_community.embeddings import HuggingFaceInferenceAPIEmbeddings
from dotenv import load_dotenv
load_dotenv() 

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_FALLBACK_DIM = 3072

_active_model = None
_model_type: str | None = None  

def chcek_gemini():
 " Try one embed call to verify gemini is reachable "
 try:
        model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            google_api_key=settings.GEMINI_API_KEY,
        )
        model.embed_query("probe")
        logfire.info("Gemini embeddings ready (gemini-embedding-2-preview, 3072-dim).")
        return model
 except Exception as e:
        logfire.warning(f"Gemini probe failed: {e}. Will use Qwen3 for fallback.")
        return None

def _load_fallback():
    model = HuggingFaceInferenceAPIEmbeddings(
    api_key=settings.HUGGINGFACE_API_KEY,
    model_name="Qwen/Qwen3-Embedding-8B")
    logfire.info("Loading sentence-transformers fallback (Qwen3, 3072-dim).")
    return model

def _init():
    global _active_model, _model_type
    if _active_model is not None:
        return
    gemini = chcek_gemini()
    if gemini:
        _active_model = gemini
        _model_type = "gemini"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"
 
def get_embedding_dim() -> int:
  _init()
  # return it to gemini dimension or Qwen dimension
  return _GEMINI_DIM if _model_type == "gemini" else _FALLBACK_DIM

def _embed_batch(batch: list[str]) -> list[list[float]]:
  """ attempt 4 times and help us to convert our data """
  import time
  if _model_type == "gemini":
        
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ("429", "rate", "quota", "resource_exhausted"))
                if is_rate_limit and attempt < 3:
                    wait = 2 ** attempt
                    logfire.warning(
                        f"Gemini rate limit hit — retrying in {wait}s "
                        f"(attempt {attempt + 1}/4)."
                    )
                    time.sleep(wait)
                else:
                    logfire.error(f"Gemini embedding failed: {e}")
                    raise
        raise RuntimeError("Gemini rate limit persisted after 4 attempts.")
  else:
        return _active_model.encode(batch, show_progress_bar=False).tolist()

def embed_query(query: str) -> list[float]:
    """here we convert user query into embedding for reterive"""
    _init()
    if _model_type == "gemini":
        return _active_model.embed_query(query)
    return _active_model.encode([query])[0].tolis()

def embed_texts(texts: list[str]) -> list[list[float]]:
    """store our embeddings in a batch with indexing which will helpful for reterival"""
    _init()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        with logfire.span("Embed batch", model=_model_type, start=i, size=len(batch)):
            all_embeddings.extend(_embed_batch(batch))
    return all_embeddings
        








































