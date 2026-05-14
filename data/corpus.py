from src.models import Document

DOCUMENTS = [
    Document(
        doc_id="doc_load_balancing",
        text=(
            "Load balancing distributes incoming network traffic across multiple servers to ensure "
            "no single server bears too much demand. Common strategies include round-robin, least "
            "connections, and weighted distribution. During peak traffic periods, an effective load "
            "balancer can dynamically adjust routing weights based on real-time server health checks "
            "and current connection counts. Layer 7 load balancers can inspect HTTP headers and route "
            "requests based on URL paths or cookie values, enabling more sophisticated traffic management. "
            "Hardware load balancers offer dedicated throughput but are expensive, while software-based "
            "solutions like NGINX and HAProxy provide flexibility at lower cost."
        ),
        metadata={"title": "Load Balancing Fundamentals", "topic": "traffic_management"},
    ),
    Document(
        doc_id="doc_consensus",
        text=(
            "Consensus algorithms enable distributed systems to agree on a single value even when "
            "some nodes fail. Raft simplifies this by electing a leader that manages log replication "
            "across followers. If the leader crashes, a new election begins after a randomized timeout. "
            "Paxos, while theoretically elegant, is notoriously difficult to implement correctly. "
            "Both protocols guarantee safety under network partitions but sacrifice availability, "
            "consistent with the CAP theorem. In practice, systems like etcd use Raft for configuration "
            "management, while Google's Spanner uses a variant of Paxos combined with TrueTime for "
            "globally consistent transactions."
        ),
        metadata={"title": "Consensus in Distributed Systems", "topic": "consensus"},
    ),
    Document(
        doc_id="doc_replication",
        text=(
            "Data replication copies information across multiple nodes to improve availability and "
            "fault tolerance. Synchronous replication waits for all replicas to acknowledge a write "
            "before confirming to the client, providing strong consistency but higher latency. "
            "Asynchronous replication confirms writes immediately and propagates changes in the "
            "background, offering lower latency at the risk of data loss during node failures. "
            "Semi-synchronous replication is a middle ground: it waits for at least one replica to "
            "acknowledge before confirming. Conflict resolution in multi-leader replication often "
            "relies on last-write-wins or custom merge functions."
        ),
        metadata={"title": "Replication Strategies", "topic": "replication"},
    ),
    Document(
        doc_id="doc_caching",
        text=(
            "Caching stores frequently accessed data in fast storage layers to reduce database load "
            "and improve response times. A cache-aside pattern lets the application manage cache "
            "population on misses, while write-through caches update the backing store and cache "
            "simultaneously. Cache invalidation remains one of the hardest problems in computer "
            "science. Time-to-live values help bound staleness, but thundering herd problems can "
            "occur when many cache entries expire simultaneously. Distributed caches like Redis "
            "and Memcached add complexity around consistency but enable horizontal scaling of the "
            "caching layer itself."
        ),
        metadata={"title": "Caching Patterns", "topic": "caching"},
    ),
    Document(
        doc_id="doc_autoscaling",
        text=(
            "Autoscaling automatically adjusts compute resources based on current demand. Horizontal "
            "scaling adds or removes server instances, while vertical scaling resizes existing machines. "
            "Reactive autoscaling responds to metrics like CPU utilization and request queue depth with "
            "configurable cooldown periods to prevent oscillation. Predictive autoscaling uses historical "
            "traffic patterns to pre-provision capacity before anticipated demand spikes. Cloud providers "
            "offer managed autoscaling groups that integrate with load balancers and health checks. "
            "The challenge is setting appropriate thresholds: too aggressive wastes money on idle "
            "resources, too conservative leads to degraded performance under peak load."
        ),
        metadata={"title": "Autoscaling Systems", "topic": "scaling"},
    ),
    Document(
        doc_id="doc_partitioning",
        text=(
            "Data partitioning splits a dataset across multiple nodes to distribute storage and query "
            "load. Hash-based partitioning applies a hash function to a key and assigns it to a node, "
            "providing even distribution but making range queries expensive. Range-based partitioning "
            "assigns contiguous key ranges to nodes, enabling efficient range scans but risking hot "
            "spots if access patterns are skewed. Consistent hashing minimizes data movement when "
            "nodes join or leave the cluster. Cross-partition queries require scatter-gather patterns "
            "that add latency and complexity."
        ),
        metadata={"title": "Data Partitioning", "topic": "partitioning"},
    ),
    Document(
        doc_id="doc_fault_tolerance",
        text=(
            "Fault tolerance ensures a system continues operating when components fail. Circuit "
            "breakers prevent cascading failures by stopping requests to unhealthy services after "
            "a threshold of errors is reached. Bulkhead patterns isolate failures to specific "
            "subsystems, preventing a single slow dependency from consuming all available threads. "
            "Retry logic with exponential backoff handles transient failures without overwhelming "
            "recovering services. Health checks and heartbeat mechanisms detect failed nodes so "
            "traffic can be rerouted. Chaos engineering practices like Netflix's Chaos Monkey "
            "deliberately inject failures to validate system resilience."
        ),
        metadata={"title": "Fault Tolerance Patterns", "topic": "reliability"},
    ),
    Document(
        doc_id="doc_consistency_models",
        text=(
            "Distributed systems offer various consistency models with different trade-offs. Strong "
            "consistency guarantees that all reads reflect the most recent write, but requires "
            "coordination that increases latency. Eventual consistency allows temporary divergence "
            "between replicas, converging over time. Causal consistency preserves the order of "
            "causally related operations while allowing concurrent operations to be seen in different "
            "orders. Linearizability is the strongest single-object consistency model, making the "
            "system behave as if there is only one copy of the data. Applications choose their "
            "consistency model based on requirements: banking systems need strong consistency, while "
            "social media feeds can tolerate eventual consistency."
        ),
        metadata={"title": "Consistency Models", "topic": "consistency"},
    ),
    Document(
        doc_id="doc_monitoring",
        text=(
            "Monitoring distributed systems requires collecting metrics, logs, and traces across all "
            "services. The four golden signals are latency, traffic, errors, and saturation. "
            "Distributed tracing tools like Jaeger and Zipkin propagate trace IDs across service "
            "boundaries to reconstruct request paths. Metrics aggregation with Prometheus enables "
            "alerting on anomalies such as increased error rates or P99 latency spikes. Log "
            "correlation ties events across services using request identifiers. Effective dashboards "
            "surface symptoms rather than causes, enabling operators to quickly identify which "
            "component is degraded during incidents."
        ),
        metadata={"title": "Distributed Systems Monitoring", "topic": "observability"},
    ),
    Document(
        doc_id="doc_cap_theorem",
        text=(
            "The CAP theorem states that a distributed system can provide at most two of three "
            "guarantees: consistency, availability, and partition tolerance. Since network partitions "
            "are inevitable in distributed systems, the practical choice is between consistency and "
            "availability during a partition. CP systems like ZooKeeper refuse to serve requests "
            "during partitions to maintain consistency. AP systems like Cassandra continue serving "
            "requests but may return stale data. The PACELC theorem extends CAP by noting that even "
            "without partitions, systems must choose between latency and consistency. Most real-world "
            "systems make nuanced choices, offering tunable consistency levels per operation."
        ),
        metadata={"title": "CAP Theorem and Trade-offs", "topic": "distributed_theory"},
    ),
]
