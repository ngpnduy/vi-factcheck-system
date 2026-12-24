from rank_bm25 import BM25Okapi


def bm25_candidates(claim_segmented, sentences, limit=20):
    if not sentences:
        raise ValueError("No article sentences")
    corpus = [s["segmented"].casefold().split() for s in sentences]
    scores = BM25Okapi(corpus, k1=1.5, b=0.75).get_scores(claim_segmented.casefold().split())
    ids = sorted(range(len(sentences)), key=lambda i: (-float(scores[i]), i))[:limit]
    return ids, [float(scores[i]) for i in ids]
