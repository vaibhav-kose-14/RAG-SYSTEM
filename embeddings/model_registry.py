"""
embeddings/model_registry.py
Catalogue of supported SentenceTransformer models with their output dimensions.
Allows runtime validation before building a FAISS index.
"""

# Maps HuggingFace model ID → output embedding dimension
MODEL_REGISTRY: dict[str, int] = {
    # Fast, small — great for CPU inference
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "sentence-transformers/all-MiniLM-L12-v2": 384,

    # High quality general-purpose
    "sentence-transformers/all-mpnet-base-v2": 768,
    "sentence-transformers/multi-qa-mpnet-base-dot-v1": 768,

    # Multi-lingual
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": 384,

    # OpenAI (used via API — not SentenceTransformers)
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


def get_embedding_dim(model_name: str) -> int:
    """
    Return the output dimension for a given model name.
    Falls back to 768 with a warning for unknown models.
    """
    if model_name in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_name]
    # Unknown model: default to 768 and let the user verify
    import warnings
    warnings.warn(
        f"Model '{model_name}' not in registry. Defaulting dimension to 768. "
        "Set EMBEDDING_DIMENSION in .env if this is wrong.",
        UserWarning,
        stacklevel=2,
    )
    return 768
