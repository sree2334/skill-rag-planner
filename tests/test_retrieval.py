from skillrag.eval.metrics import complete_at_k, mrr, ndcg_at_k, recall_at_k
from skillrag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HashingEmbedder,
    HybridRetriever,
    Pipeline,
    expand_by_dependencies,
    tokenize,
)


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Put the blocks into the drawers") == ["put", "block", "drawer"]


def test_bm25_ranks_obvious_skill_first(lib):
    hits = BM25Retriever(lib).search("press the conveyor button", 3)
    assert hits[0].skill == "press_button"


def test_hybrid_is_union_of_rankings(lib):
    bm, dense = BM25Retriever(lib), DenseRetriever(lib, HashingEmbedder())
    hits = HybridRetriever([bm, dense]).search("pour water into the cup", 5)
    assert "pour" in [h.skill for h in hits]
    assert len({h.skill for h in hits}) == 5


def test_metrics():
    ranked = ["a", "x", "b", "y"]
    rel = {"a", "b"}
    assert recall_at_k(ranked, rel, 2) == 0.5
    assert complete_at_k(ranked, rel, 3) == 1.0
    assert mrr(ranked, rel) == 1.0
    assert 0 < ndcg_at_k(ranked, rel, 3) < 1


def test_dependency_expansion_adds_open_drawer(lib, tasks):
    t = next(t for t in tasks if t.family == "drawer_store" and "open_drawer" in t.relevant_skills)
    out = expand_by_dependencies(["place_in_drawer"], lib, t.world, lib.names())
    assert "open_drawer" in out
    assert any(s.startswith("pick_from") or s == "unstack" for s in out)


def test_expansion_improves_completeness(lib, tasks):
    bm = BM25Retriever(lib)
    plain, exp = Pipeline(bm, lib), Pipeline(bm, lib, expand=True)
    rate = lambda p: sum(set(t.relevant_skills) <= set(p.retrieve(t.instruction, t.world, 5)) for t in tasks)  # noqa: E731
    assert rate(exp) > rate(plain)
