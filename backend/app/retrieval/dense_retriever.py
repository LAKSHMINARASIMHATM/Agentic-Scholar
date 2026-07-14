"""
AgenticScholar — Dense Retriever
Uses BAAI/bge-small-en-v1.5 + ChromaDB for semantic search.

Why bge-small over MiniLM:
  bge-small achieves higher BEIR benchmark scores (~51.3 vs ~49.5)
  while remaining small (133MB) and fast on CPU. It also supports
  the recommended query prefix "Represent this sentence for searching
  relevant passages:" which improves recall for academic text.
"""
from __future__ import annotations

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from app.models.paper import PaperChunk
from app.models.retrieval import RetrievalResult
from app.utils.config import get_settings
from app.utils.logger import logger

# Query prefix recommended by BGE for retrieval tasks
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseRetriever:
    """
    Dense semantic retriever using BGE-small + ChromaDB.
    Supports both indexing and querying.
    """

    def __init__(self):
        settings = get_settings()
        self._embedding_model_name = settings.embedding_model
        self._persist_dir = settings.chroma_persist_dir
        self._collection_name = settings.chroma_collection
        self._model: SentenceTransformer | None = None
        self._collection: chromadb.Collection | None = None

    def _load_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info(f"Loading embedding model: {self._embedding_model_name}")
            self._model = SentenceTransformer(self._embedding_model_name)
            logger.info("Embedding model loaded.")
        return self._model

    def _get_collection(self) -> chromadb.Collection:
        if self._collection is None:
            client = chromadb.PersistentClient(
                path=self._persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            self._collection = client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def index_documents(self, chunks: list[PaperChunk], batch_size: int = 64) -> None:
        """
        Embed and store all chunks in ChromaDB.
        Skips chunks already present (idempotent).
        """
        collection = self._get_collection()
        model = self._load_model()

        # Filter already-indexed chunks
        existing_ids = set(collection.get(include=[])["ids"])
        new_chunks = [c for c in chunks if c.chunk_id not in existing_ids]

        if not new_chunks:
            logger.info("All chunks already indexed in ChromaDB. Nothing to do.")
            return

        logger.info(f"Indexing {len(new_chunks)} new chunks into ChromaDB...")

        for i in range(0, len(new_chunks), batch_size):
            batch = new_chunks[i : i + batch_size]
            texts = [c.text for c in batch]

            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()

            collection.add(
                ids=[c.chunk_id for c in batch],
                embeddings=embeddings,
                documents=texts,
                metadatas=[
                    {
                        "arxiv_id": c.arxiv_id,
                        "title": c.title,
                        "authors": ", ".join(c.authors[:3]),
                        "year": c.year,
                        "pdf_url": c.pdf_url,
                        "chunk_index": c.chunk_index,
                    }
                    for c in batch
                ],
            )
            logger.info(f"  Indexed batch {i // batch_size + 1} ({len(batch)} chunks)")

        logger.info(
            f"ChromaDB collection now has {collection.count()} total chunks."
        )

    def search(self, query: str, top_k: int = 20) -> list[RetrievalResult]:
        """
        Search ChromaDB for the top_k most similar chunks.

        Returns:
            List of RetrievalResult sorted by descending cosine similarity.
        """
        collection = self._get_collection()
        model = self._load_model()

        if collection.count() == 0:
            logger.warning("ChromaDB collection is empty. Run ingestion first.")
            return []

        # BGE query prefix improves retrieval quality
        prefixed_query = BGE_QUERY_PREFIX + query
        query_embedding = model.encode(
            prefixed_query, normalize_embeddings=True
        ).tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        retrieval_results: list[RetrievalResult] = []
        for i, (doc, meta, dist) in enumerate(
            zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ):
            # ChromaDB cosine distance → similarity: similarity = 1 - distance
            similarity = 1.0 - float(dist)
            retrieval_results.append(
                RetrievalResult(
                    chunk_id=results["ids"][0][i],
                    arxiv_id=meta["arxiv_id"],
                    title=meta["title"],
                    authors=[a.strip() for a in meta["authors"].split(",")],
                    year=int(meta["year"]),
                    pdf_url=meta["pdf_url"],
                    text=doc,
                    score=similarity,
                    retrieval_method="dense",
                    dense_rank=i + 1,
                )
            )

        return retrieval_results

    @property
    def document_count(self) -> int:
        return self._get_collection().count()
