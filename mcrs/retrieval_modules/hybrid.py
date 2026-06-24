"""Hybrid retrieval that combines lexical BM25 and dense BERT candidates."""
from __future__ import annotations

from .bert import BERT_MODEL
from .bm25 import BM25_MODEL


class HYBRID_BM25_BERT_MODEL:
    """Merge BM25 and BERT retrieval with weighted reciprocal-rank fusion."""

    def __init__(
        self,
        dataset_name: str,
        split_types: list[str],
        corpus_types: list[str],
        cache_dir: str = "./cache",
        bm25_weight: float = 1.0,
        bert_weight: float = 0.35,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = BM25_MODEL(dataset_name, split_types, corpus_types, cache_dir)
        self.bert = BERT_MODEL(dataset_name, split_types, corpus_types, cache_dir)
        self.bm25_weight = bm25_weight
        self.bert_weight = bert_weight
        self.rrf_k = rrf_k

    def _fuse_rankings(self, rankings: list[tuple[list[str], float]], topk: int) -> list[str]:
        scores: dict[str, float] = {}
        first_seen: dict[str, int] = {}
        seen_order = 0
        for track_ids, weight in rankings:
            for rank, track_id in enumerate(track_ids, start=1):
                if track_id not in first_seen:
                    first_seen[track_id] = seen_order
                    seen_order += 1
                scores[track_id] = scores.get(track_id, 0.0) + weight / (self.rrf_k + rank)

        ranked = sorted(
            scores,
            key=lambda track_id: (-scores[track_id], first_seen[track_id]),
        )
        return ranked[:topk]

    def text_to_item_retrieval(self, query: str, topk: int) -> list[str]:
        bm25_items = self.bm25.text_to_item_retrieval(query, topk=topk)
        bert_items = self.bert.text_to_item_retrieval(query, topk=topk)
        return self._fuse_rankings(
            [
                (bm25_items, self.bm25_weight),
                (bert_items, self.bert_weight),
            ],
            topk,
        )

    def batch_text_to_item_retrieval(self, queries: list[str], topk: int) -> list[list[str]]:
        bm25_results = self.bm25.batch_text_to_item_retrieval(queries, topk=topk)
        bert_results = self.bert.batch_text_to_item_retrieval(queries, topk=topk)
        return [
            self._fuse_rankings(
                [
                    (bm25_items, self.bm25_weight),
                    (bert_items, self.bert_weight),
                ],
                topk,
            )
            for bm25_items, bert_items in zip(bm25_results, bert_results)
        ]
