import json
import numpy as np
import redis.asyncio as aioredis
from sentence_transformers import SentenceTransformer
from src.config import Config  # Updated to match your project structure

# Initialize the model globally to avoid reloading on every request
_model = SentenceTransformer("all-MiniLM-L6-v2")
_CACHE_PREFIX = "semantic:"
_EMB_PREFIX = "emb:"

def _cosine_similarity(a: list, b: list) -> float:
    va, vb = np.array(a), np.array(b)
    # Calculates cosine similarity between the two embedding vectors[cite: 7]
    return float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))

def _embed(text: str) -> list:
    # Encodes the input text into a list format suitable for JSON storage[cite: 7]
    return _model.encode(text).tolist()

async def cache_get(redis: aioredis.Redis, config: Config, query: str) -> str | None:
    query_emb = _embed(query)
    
    # Iterate through all stored embeddings[cite: 7]
    async for key in redis.scan_iter(f"{_EMB_PREFIX}*"):
        raw_emb = await redis.get(key)
        if not raw_emb:
            continue
            
        stored_emb = json.loads(raw_emb)
        
        # Check if the similarity meets the configured threshold[cite: 7]
        if _cosine_similarity(query_emb, stored_emb) >= getattr(config, 'cache_similarity_threshold', 0.90):
            # Ensure key is a string (Redis sometimes returns bytes)
            key_str = key.decode('utf-8') if isinstance(key, bytes) else key
            cache_key = key_str.replace(_EMB_PREFIX, _CACHE_PREFIX)
            
            cached_result = await redis.get(cache_key)
            if cached_result:
                # Return the decoded output response string
                return cached_result.decode('utf-8') if isinstance(cached_result, bytes) else cached_result
                
    return None

async def cache_set(redis: aioredis.Redis, config: Config, query: str, result: str) -> None:
    # Use absolute hash as a unique suffix[cite: 7]
    key_suffix = str(abs(hash(query))) 
    ttl = getattr(config, 'cache_ttl', 3600)  # Default to 1 hour if not in config
    
    # Store the output query and the input query embedding[cite: 7]
    await redis.setex(f"{_CACHE_PREFIX}{key_suffix}", ttl, result)
    await redis.setex(f"{_EMB_PREFIX}{key_suffix}", ttl, json.dumps(_embed(query)))

    