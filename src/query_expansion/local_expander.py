from __future__ import annotations


class LocalQueryExpander:
    """Mocks LLM-based query rewriting with simple keyword augmentation.

    This is a deterministic stand-in for a GenerativeModel that would
    rewrite queries for better embedding coverage. It matches keywords
    in the query and appends related domain terms.
    """

    KEYWORD_MAP: dict[str, list[str]] = {
        "load": ["scaling", "throughput", "capacity planning"],
        "peak": ["burst traffic", "autoscaling", "rate limiting"],
        "fail": ["fault tolerance", "recovery", "redundancy"],
        "failure": ["fault tolerance", "failover", "recovery"],
        "consistency": ["replication", "synchronization", "CAP theorem"],
        "partition": ["network split", "CAP theorem", "availability"],
        "consensus": ["Paxos", "Raft", "leader election"],
        "replication": ["data copying", "replica synchronization", "consistency"],
        "cache": ["eviction", "TTL", "cache invalidation"],
        "latency": ["response time", "performance", "tail latency"],
        "scale": ["horizontal scaling", "sharding", "partitioning"],
        "slow": ["latency", "bottleneck", "performance degradation"],
        "broken": ["fault", "error handling", "system failure"],
        "data": ["storage", "persistence", "durability"],
        "node": ["server", "instance", "cluster member"],
    }

    def expand(self, query: str) -> str:
        query_lower = query.lower()
        related_terms: list[str] = []

        for keyword, terms in self.KEYWORD_MAP.items():
            if keyword in query_lower:
                for term in terms:
                    if term.lower() not in query_lower and term not in related_terms:
                        related_terms.append(term)

        if not related_terms:
            return query

        selected = related_terms[:5]
        return f"{query} Related: {', '.join(selected)}"
