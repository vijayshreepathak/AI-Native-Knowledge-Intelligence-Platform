"""Search result explainability — why each result ranked."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class RankExplanation:
    doc_id: str
    final_score: float
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    keyword_score: float = 0.0
    semantic_score: float = 0.0
    entity_score: float = 0.0
    graph_score: float = 0.0
    keyword_rank: Optional[int] = None
    semantic_rank: Optional[int] = None
    entity_rank: Optional[int] = None
    graph_rank: Optional[int] = None
    matched_signals: List[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "final_score": round(self.final_score, 4),
            "rrf_score": round(self.rrf_score, 4),
            "rerank_score": round(self.rerank_score, 4),
            "scores": {
                "keyword": round(self.keyword_score, 4),
                "semantic": round(self.semantic_score, 4),
                "entity": round(self.entity_score, 4),
                "graph": round(self.graph_score, 4),
            },
            "ranks": {
                "keyword": self.keyword_rank,
                "semantic": self.semantic_rank,
                "entity": self.entity_rank,
                "graph": self.graph_rank,
            },
            "matched_signals": self.matched_signals,
            "summary": self.summary,
        }


class ExplainabilityEngine:
    def explain(
        self,
        doc_id: str,
        final_score: float,
        rrf_score: float,
        rerank_score: float,
        scores: Dict[str, float],
        ranks: Dict[str, Optional[int]],
    ) -> RankExplanation:
        signals: List[str] = []
        kw = scores.get("keyword", 0.0)
        sem = scores.get("semantic", 0.0)
        ent = scores.get("entity", 0.0)
        graph = scores.get("graph", 0.0)

        if kw > 0:
            signals.append(f"Keyword match (BM25 score: {kw:.2f})")
        if sem > 0.5:
            signals.append(f"Strong semantic similarity ({sem:.2f})")
        elif sem > 0:
            signals.append(f"Semantic relevance ({sem:.2f})")
        if ent > 0:
            signals.append(f"Entity match ({ent:.0f} mentions)")
        if graph > 0:
            signals.append(f"Knowledge graph connection ({graph:.2f})")

        kr = ranks.get("keyword")
        sr = ranks.get("semantic")
        if kr and kr <= 3:
            signals.append(f"Top-{kr} keyword result")
        if sr and sr <= 3:
            signals.append(f"Top-{sr} semantic result")

        summary = self._build_summary(signals, final_score)
        return RankExplanation(
            doc_id=doc_id,
            final_score=final_score,
            rrf_score=rrf_score,
            rerank_score=rerank_score,
            keyword_score=kw,
            semantic_score=sem,
            entity_score=ent,
            graph_score=graph,
            keyword_rank=kr,
            semantic_rank=sr,
            entity_rank=ranks.get("entity"),
            graph_rank=ranks.get("graph"),
            matched_signals=signals,
            summary=summary,
        )

    def _build_summary(self, signals: List[str], score: float) -> str:
        if not signals:
            return "Matched via hybrid fusion with moderate relevance."
        primary = signals[0]
        if len(signals) > 1:
            return f"{primary}. Also: {', '.join(signals[1:3])}."
        return f"{primary}. Final relevance: {score:.2f}."
