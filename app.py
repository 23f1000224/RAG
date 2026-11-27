import os
import re
import logging
import math
import threading

from collections import Counter, OrderedDict
from typing import List, Optional

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastembed import TextEmbedding


logging.basicConfig(level=logging.INFO)
log = logging.getLogger("rag-colosseum")

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)


# ============================================================
# 50-PASSAGE KNOWLEDGE BASE
# Keep these passages unchanged for the assignment.
# ============================================================

PASSAGES = [

"""Raft consensus requires a quorum of 4 nodes to commit a log entry. The leader sends 150ms heartbeats to prevent follower election timeouts. Network partitions cause the minority partition to stop accepting writes. Log compaction via snapshotting reduces replay time after a crash. etcd and CockroachDB both implement Raft for replicated state machines.""",

"""Multi-Paxos consensus coordinates distributed replicated state without a single permanent master. Leader leases establish proposal rights for lease terms of 500ms before re-election. In the accept phase, a commit quorum of 5 acceptors must acknowledge the ballot number. Proposers resolve ballot conflicts through randomized backoff intervals. Google Chubby and Apache ZooKeeper incorporate Paxos-family consensus protocols.""",

"""Epidemic gossip protocols spread cluster membership updates in logarithmic rounds. The phi accrual failure detector triggers node suspicion after a 250ms suspicion timeout. If network ping latency pushes the accrual metric past 0.7, the cluster marks the node dead. Anti-entropy background exchanges repair missing data versions across healthy nodes. Apache Cassandra relies on gossip for ring state coordination.""",

"""The SWIM membership protocol provides weakly-consistent cluster membership with bounded false-positive rates. Nodes transmit ping probes periodically with a ping interval of 150ms. When an indirect ping probe fails, suspect timeout counters initiate dead-node eviction after crossing 0.85. Dissemination piggybacks membership updates onto outgoing probe packets to minimize packet overhead. HashiCorp Consul implements SWIM for decentralized cluster health monitoring.""",

"""Two-phase commit coordinates atomic distributed transactions across independent resource managers. The coordinator aborts the transaction if any participant fails to reply within a 1000ms prepare timeout. In three-phase commit, non-blocking progress is guaranteed by requiring a pre-commit quorum of 2 participants. Presumed-abort optimizations eliminate logging coordinator decisions for rolled-back transactions. Distributed deadlocks during phase one are detected using cycle detection on wait-for graphs.""",

"""The Saga pattern orchestrates distributed long-running transactions across independent microservices using compensating actions. Forward execution steps timeout and trigger backward compensation if service responses exceed 100ms. Orchestration coordinators retry idempotent compensating steps across a minimum of 4 service retries before alerting. Unlike atomic two-phase commit, intermediate states remain visible to concurrent transactions across services. Temporal and Uber Cadence utilize sagas for resilient distributed workflows.""",

"""Consistent hashing maps nodes and keys onto a virtual ring to balance partition loads. When key redistribution skew exceeds a 0.5 threshold, virtual nodes are dynamically allocated to smooth variance. Vector clocks track causal event ordering across concurrent distributed replicas without synchronized clocks. Dynamic read repair discovers stale replicas during quorum read operations within 200ms intervals. Amazon Dynamo popularized this decentralized replication architecture.""",

"""Rendezvous hashing assigns object keys to highest-ranking server nodes through pseudo-random score evaluation. Hash weight multipliers scale server selection when load capacity distribution crosses a 0.7 threshold. When servers fail, displaced keys fail over to the next highest-scoring node within 500ms. Unlike consistent hash rings, rendezvous hashing eliminates virtual node maintenance overhead completely. Proxy caches like Squid and Envoy use highest random weight hashing for backend routing.""",

"""Vector clocks capture partial ordering and causal relationships among concurrent events in distributed stores. When read repairs detect version concurrency, divergence resolution triggers within 250ms of replica discovery. Version vectors prune stale ancestor entries when actor membership counts exceed 4 replicas. Conflict resolution delegates sibling merges to application-specific resolution routines when clocks are concurrent. Riak KV relies on vector clocks for causality tracking across multi-master replicas.""",

"""Hybrid logical clocks provide monotonic causality tracking by combining physical hardware timers with logical sequence counters. Clock synchronization algorithms bound maximum physical time drift within 100ms across all cluster nodes. If physical time advances past logical timestamps, the logical offset resets when skew drops below 0.9. Hybrid logical clocks produce single 64-bit timestamps without unbounded vector size inflation. CockroachDB and MongoDB use hybrid logical clocks for linearizable distributed read timestamps.""",

"""Stochastic gradient descent updates model weights iteratively using sampled mini-batches. Training mini-batches are grouped into sizes of 32 samples per forward step. The optimizer applies a base learning rate of 0.1 to scale weight gradient updates. Momentum accumulates historical gradient vectors to accelerate traversal through shallow saddle points. Weight decay provides L2 regularization to prevent over-parameterized models from overfitting.""",

"""AdamW stabilizes adaptive parameter updates by decoupling weight decay regularization from gradient moment updates. First and second exponential moment vectors track running gradients across mini-batches of 32 samples. The initial learning rate schedule initializes step updates at 0.1 prior to cosine annealing. Decoupled weight decay applies L2 penalties directly to parameters without distorting adaptive learning rates. HuggingFace transformers employ AdamW as the standard optimizer for foundation model pre-training.""",

"""Transformer encoders use multi-head self-attention mechanisms to capture long-range contextual token representations. The deep backbone stack consists of 3 sequential transformer blocks with residual connections. Warmup scheduling ramps up the step learning rate toward 0.1 before cosine decay begins. Layer normalization stabilizes hidden state activations across varying input sequence lengths. Positional embeddings inject positional sequence order into permutation-invariant attention computations.""",

"""Autoregressive transformer decoders generate token sequences iteratively using causal attention masks. The causal generative model stacks 3 transformer blocks configured with rotary position embeddings. Training sequences partition token streams into window lengths of 32 tokens per gradient step. Causal masking zeros future token attention weights to enforce unidirectional auto-regressive generation. Modern generative models like LLaMA and GPT rely on decoder-only autoregressive architectures.""",

"""Binary logistic regression maps linear logit combinations into probabilistic predictions via sigmoid activation. Classification decisions categorize positive predictions whenever estimated class probability exceeds 0.85. Evaluation validation batches process 32 instances simultaneously during offline scoring passes. Expected calibration error quantifies probability deviation between predicted confidences and true empirical accuracy. Temperature scaling adjusts logit temperatures to produce well-calibrated posterior probabilities without degrading accuracy.""",

"""Support vector machines construct maximum-margin hyperplanes to separate high-dimensional feature distributions. The soft-margin optimization penalty penalizes margin violations exceeding a slack threshold of 0.5. Training optimization solves dual quadratic programs across sub-sampled chunks of 64 support vectors. Radial basis function kernels project non-linear decision boundaries into infinite-dimensional Hilbert spaces. Platt scaling fits logistic sigmoids over raw SVM output distances to derive posterior confidence probabilities.""",

"""Multi-layer perceptrons learn hierarchical feature abstractions through stacked non-linear transformations. The feedforward classifier contains 4 hidden dense layers with GELU activations. Dropout randomly zeros unit outputs with probability exceeding 0.9 to prevent co-adaptation. Batch normalization normalizes internal activation distributions across training minibatches. Gradient clipping bounds the L2 norm of parameter gradients to avoid catastrophic exploding gradients.""",

"""Residual convolutional networks mitigate vanishing gradients across deep computer vision architectures using identity skip connections. The feature extraction backbone organizes 6 residual bottleneck blocks grouped into spatial resolution stages. Spatial feature dropout suppresses activation feature maps when unit correlation exceeds 0.9. Convolutions apply spatial kernels across input feature dimensions to learn translation-invariant spatial representations. ResNet and ConvNeXt architectures demonstrate that skip connections enable stable convergence in deep networks.""",

"""Batch normalization accelerates neural network training by normalizing layer input distributions across mini-batch dimensions. Normalization statistics calculate empirical mean and variance over batch sizes of 64 training examples. If running variance moving averages diverge beyond a 0.9 threshold, momentum updates re-calibrate batch statistics. Learnable affine scale and shift parameters restore network representational capacity after zero-mean scaling. Modern vision architectures integrate batch normalization immediately prior to non-linear activation functions.""",

"""Layer normalization computes normalization statistics independently across feature channel dimensions for each sequence sample. Deep transformer stacks apply pre-layer normalization across 6 sequential attention layers. The optimization pipeline configures learning rate warmup targets of 0.05 to prevent gradient explosion. Unlike batch normalization, layer normalization computes identical statistics during training and inference without batch dependence. Natural language processing models depend on layer normalization for recurrent and attention sequence processing.""",

"""PostgreSQL manages relational table storage using page-level multi-version concurrency control. Database server instances listen for incoming client socket connections on port 9200. Connection poolers like PgBouncer disconnect idle backend connections after a 500ms timeout. The write-ahead log ensures crash recovery by persisting transaction records before dirty buffer flushes. Vacuum processes clean dead row versions created by updates and deletes to prevent table bloat.""",

"""MySQL InnoDB implements multi-version concurrency control using undo log segments and clustered index storage. Server daemons accept incoming client connections on default network port 5432. Transaction lock wait timers abort blocked queries if row lock acquisition exceeds 500ms. Undo logs record prior row versions to reconstruct consistent read views without table-level locking. Purge threads asynchronously deallocate committed undo log pages to reclaim tablespace.""",

"""B+ Tree data structures provide balanced logarithmic search and sequential range scan access. Internal index pages split when node fill capacity surpasses a 0.5 saturation ratio. Bulk insert workloads group leaf index modifications into 128 record chunks to minimize random I/O. Clustered indexes determine physical storage order on primary disk pages to maximize cache locality. Page latching protocols enforce concurrent thread safety during structural page split operations.""",

"""Log-structured merge trees optimize write-heavy workloads by buffering incoming modifications in memory before sequential disk writes. Compaction processes merge sorted runs into lower levels when level size saturation exceeds 0.85. Memory tables flush immutable write buffers in chunks of 64 records to sequential SSTable files. Bloom filters allow fast point lookups by determining key absence without performing disk reads. RocksDB and Apache Cassandra use LSM trees to achieve high write throughput.""",

"""MongoDB organizes schemaless documents inside scalable sharded collections across cluster replica sets. Daemon processes listen for client wire traffic over default port 9200 on each node. Write concern requires acknowledgment from a replica quorum of 4 members to confirm persistence. WiredTiger storage engine utilizes log-structured storage algorithms with Snappy compression for high throughput. Secondary nodes asynchronously replay the primary oplog to maintain read replica synchronization.""",

"""Apache Cassandra distributes partition rows across peer-to-peer storage clusters using token-based ring partitioning. Database nodes listen for client CQL requests on native transport port 6379. Consistency levels require acknowledgment from a quorum of 2 replica nodes before write confirmation. Memtables persist incoming mutations sequentially to commit logs before flushing immutable SSTables to disk. Read repairs update out-of-sync replicas asynchronously in the background when replica checksums disagree.""",

"""Redis operates as an in-memory key-value data store optimized for sub-millisecond retrieval. By default the Redis server daemon process binds to network port 27017 for TCP traffic. Client connections terminate when idle connection durations exceed the configured 100ms limit. Redis persistence snapshotting writes point-in-time RDB files and appends commands to the AOF log. The LRU eviction algorithm frees memory when maximum memory limits are reached by dropping stale keys.""",

"""Memcached provides high-throughput distributed memory object caching via a multi-threaded slab allocator architecture. Daemon worker threads bind to default TCP listening port 27017 to serve cache requests. Connection timeouts terminate stalled client sockets when inactivity intervals surpass 100ms. Slab allocation avoids memory fragmentation by pre-allocating memory into slabs of specific chunk sizes. Unlike Redis, Memcached does not support disk persistence or complex data structures like sets and hashes.""",

"""Write-ahead logging guarantees ACID durability by persisting database modification logs before changes write to table data pages. Checkpoint background processes flush dirty shared buffers when checkpoint log capacity crosses 0.7 utilization. Group commit buffers batch concurrent transaction flush requests into 128 log entries per fsync disk flush. The ARIES recovery algorithm performs analysis, redo, and undo passes to recover consistent database state following crashes. Relational databases depend on WAL to survive abrupt power outages without data corruption.""",

"""Shadow paging provides atomic transaction durability by duplicating page table directories rather than maintaining write-ahead logs. The database directory flushes new page pointer arrays when modification thresholds exceed a 0.7 update ratio. Transaction prepare phases timeout and abort dirty shadow copies when commit execution exceeds 100ms. During commit, atomic pointer swapping updates the current page directory pointer to the shadow copy. SQLite supports shadow paging in rollback journal mode to ensure crash recovery without log replaying.""",

"""Transmission Control Protocol establishes reliable bidirectional byte streams using a three-way handshake. Web servers accept secure transport connections through standard listening port 9200. Retransmission timers detect dropped segments when unacknowledged packets exceed a 250ms RTO duration. Sliding window flow control advertises receiver buffer capacity to prevent receiver buffer exhaustion. Congestion control algorithms like BBR dynamically estimate bottleneck bandwidth and round-trip propagation time.""",

"""QUIC replaces legacy TCP transport by implementing multiplexed connection streams directly over UDP. Server listener sockets bind to transport port 9200 to receive client datagram packets. Stream loss detection initiates packet retransmission when probe timers exceed a 250ms loss timeout. By implementing stream multiplexing on UDP, QUIC prevents head-of-line blocking when individual packets drop. HTTP/3 mandates QUIC transport to achieve zero-RTT connection resumption and migration resilience.""",

"""The Domain Name System translates human-readable hostnames into routable internet protocol addresses. Recursive DNS resolvers query authoritative name servers over UDP transport port 27017. Resolver clients timeout unfulfilled recursive lookups when upstream authority responses exceed 100ms. Time-to-live attributes specify how long intermediate recursive caches retain authoritative record answers. DNSSEC signs resource record sets cryptographically using asymmetric keys to prevent cache poisoning attacks.""",

"""Multicast DNS discovers network services on local link subnets without requiring centralized DNS servers. Resolvers broadcast lookup datagrams over local multicast port 9200 to all peer hosts on the subnet. Local responder services timeout unacknowledged service discovery requests if peer responses exceed 1000ms. Queries append the dot-local top-level domain to restrict discovery traffic within the local broadcast domain. Apple Bonjour and Linux Avahi use mDNS for zero-configuration printer and device discovery.""",

"""HTTP/2 introduces binary framing to interleave concurrent request and response streams over a single TCP connection. Flow control credits throttle individual stream delivery when stream buffer usage crosses a 0.7 threshold. Frame multiplexing coalesces smaller binary payload frames into groups of 256 bytes per transmission unit. HPACK header compression reduces metadata transmission overhead by maintaining shared dynamic indexing tables. Stream prioritization allows browser clients to request critical CSS and script resources ahead of decorative images.""",

"""HTTP/3 redesigns web application transport by replacing TCP with QUIC over UDP to eliminate head-of-line blocking. Stream flow control limits buffer consumption when stream receiver buffer saturation crosses 0.85. Frame encoders group QPACK header instructions into compression blocks of 32 bytes per frame. QPACK accommodates out-of-order stream delivery by decoupling dynamic header tables from individual streams. Modern web browsers negotiate HTTP/3 via Alt-Svc headers to improve loading speeds on mobile networks.""",

"""Transport Layer Security encrypts communication channels to protect confidentiality and integrity across the internet. Cipher suites negotiate ephemeral Diffie-Hellman key exchange with 192 bits of cryptographic security. The TLS 1.3 handshake reduces connection setup latency by completing in a single round trip under 500ms. Zero-RTT resumption permits returning clients to transmit encrypted application data on the initial flight. Certificate validation ensures server identity by verifying the trust chain back to installed root certificate authorities.""",

"""TLS 1.2 negotiates secure transport sessions through a two-round-trip handshake between client and server. Ephemeral Diffie-Hellman parameter generation establishes forward secrecy using discrete logarithm groups of 512 bits. Initial handshake negotiation terminates if client hello responses encounter network delays exceeding 1000ms. Static RSA key exchange in TLS 1.2 is deprecated due to vulnerability to padding oracle attacks. Session tickets allow returning clients to bypass full key exchange by re-using serialized session state.""",

"""Border Gateway Protocol manages inter-domain routing decisions across autonomous systems on the global internet. Peer router daemons establish exterior BGP peering sessions over TCP port 9200. Peering keepalive timers tear down inactive BGP neighbor sessions when keepalive arrivals exceed 500ms. Path attributes like AS-PATH prevent routing loops by rejecting path vectors containing the receiving autonomous system. BGP routers exchange reachability updates to dynamically calculate optimal autonomous system paths.""",

"""Open Shortest Path First computes optimal intra-domain routing paths within autonomous networks using link-state routing. OSPF routers send link-state advertisements over IP transport port 6379 to synchronize topology databases. Neighbor adjacency fails if hello heartbeats from adjacent routers stop arriving within a 250ms dead interval. Dijkstra algorithm executes over synchronized link-state databases to compute shortest path trees from each router. OSPF partitions large enterprise networks into hierarchical areas to constrain flooding overhead.""",

"""Public key cryptography enables confidential communication and non-repudiation between untrusted network endpoints. Asymmetric key generators create digital certificates using RSA key lengths of 256 bits. Digital signature verification combines private key signing with a SHA-3 digest of the underlying payload. Hybrid cryptosystems combine asymmetric key exchange with symmetric stream encryption for performance efficiency. Perfect forward secrecy ensures past session keys remain secure even if long-term private keys are compromised.""",

"""Elliptic curve cryptography provides equivalent public-key security to RSA using substantially smaller key representations. Digital signature algorithms like ECDSA achieve high-grade cryptographic security using elliptic curves of 256 bits. Cryptographic message signing hashes payload inputs using a BLAKE2 digest function before curve multiplication. Smaller key sizes reduce memory footprints and accelerate cryptographic handshake execution on constrained devices. Ed25519 and Secp256r1 curves represent standard elliptic curve implementations in modern security protocols.""",

"""Secure credential storage requires salting and iterative key stretching before persisting user secrets in databases. Modern cryptographic hashing pipelines compute password derivations using hardened SHA-3 algorithms with random salts. Work factor tuning balances offline attack resistance against server verification latency budgets capped at 500ms. Memory-hard functions like Argon2 protect against specialized hardware brute-force attacks via parallel ASIC chips. Slow verification deliberately imposes computation costs to render offline dictionary attacks infeasible.""",

"""PBKDF2 derives cryptographic encryption keys from human passwords by repeatedly applying pseudorandom functions. The key stretching pipeline iterates HMAC evaluations using an underlying SHA-3 cryptographic hash digest. System administrators adjust iteration counts to keep derivation execution latency bounded near 1000ms per attempt. Unlike memory-hard algorithms, PBKDF2 relies primarily on computational CPU cycles without intensive RAM consumption. Modern cryptographic standards recommend high iteration counts to mitigate GPU-accelerated dictionary attacks.""",

"""Web application firewalls inspect inbound HTTP requests to intercept SQL injection and cross-site scripting attempts. Rate limiting algorithms throttle client IP addresses when request frequencies exceed a 0.85 burst threshold. Offending clients are blocked from executing sensitive API endpoints for a penalty window of 250ms. Content Security Policy headers restrict the origins from which scripts, styles, and fonts may be executed. Cross-Site Request Forgery tokens protect state-changing POST requests by proving user origin authenticity.""",

"""API gateways protect backend microservices from resource exhaustion by enforcing token bucket rate limiting. Token leak algorithms throttle client consumers when bucket consumption surpasses a 0.85 burst capacity limit. Throttled client requests receive HTTP 429 status codes with retry-after headers specifying a 100ms wait duration. Token bucket algorithms allow temporary bursts of traffic while guaranteeing sustained request rates stay bounded. Kong and AWS API Gateway use token buckets to manage multi-tenant API quotas.""",

"""Advanced Encryption Standard delivers authenticated symmetric encryption for data at rest and in transit. Secure storage engines configure AES in GCM mode using symmetric keys of 128 bits. Message authentication codes verify payload integrity using HMAC combined with a BLAKE2 cryptographic function. Initialization vectors must be unique for every encryption operation to prevent replay and ciphertext manipulation. Key rotation policies periodically replace symmetric master keys to limit data exposure windows.""",

"""ChaCha20-Poly1305 provides high-speed authenticated stream encryption optimized for software-only execution without hardware AES acceleration. Cipher implementations initialize stream ciphers using symmetric keys of 512 bits. The Poly1305 authenticator produces 128-bit integrity tags by processing ciphertext blocks with a SHA-3 primitive. Because ChaCha20 avoids table lookups, it offers natural resistance to cache-timing side-channel attacks on general CPUs. WireGuard and mobile TLS connections default to ChaCha20-Poly1305 for efficient cryptographic processing.""",

"""OAuth 2.0 Proof Key for Code Exchange secures authorization code grants on public mobile and single-page applications. The client transforms a high-entropy secret code verifier using a SHA-256 cryptographic digest to create the code challenge. Authorization servers reject authorization requests if code verification latencies exceed a 1000ms grant window. PKCE eliminates authorization code interception attacks by requiring possession of the original plaintext code verifier. Modern identity providers require PKCE for all public client authentication flows.""",

"""JSON Web Tokens transmit cryptographically verifiable claims between distributed services in compact URL-safe strings. Digital signatures verify JWT payload tampering by generating cryptographic signatures using SHA-3 digests. Verification middleware rejects expired tokens when expiration timestamp differences exceed a 500ms clock skew threshold. Tokens comprise base64url-encoded header, payload, and cryptographic signature segments separated by periods. Stateless microservices use JWTs to transmit authenticated identity claims without querying central session stores."""

]


# ============================================================
# RETRIEVAL CONFIGURATION
# ============================================================

STOPWORDS = {
    "what", "which", "who", "when", "where", "why", "how",
    "does", "do", "did", "is", "are", "was", "were",
    "the", "a", "an", "of", "for", "to", "in", "on",
    "with", "by", "from", "and", "or", "as", "at", "it",
    "this", "that", "these", "those", "be", "using",
    "use", "used", "about", "according", "passage",
    "explain", "describe", "tell", "me", "please",
    "can", "could", "would", "should", "their", "its",
    "they", "them", "than", "then", "into", "through",
    "across", "between", "per", "also", "both", "each",
    "any", "all", "there", "default", "listening"
}


# Canonical entities and aliases that actually occur in the KB.
ENTITY_ALIASES = {
    "PostgreSQL": ["postgresql", "postgres"],
    "MySQL": ["mysql"],
    "MongoDB": ["mongodb"],
    "Redis": ["redis"],
    "Memcached": ["memcached"],
    "Cassandra": ["apache cassandra", "cassandra"],
    "Raft": ["raft"],
    "Multi-Paxos": ["multi-paxos", "multipaxos"],
    "Paxos": ["paxos"],
    "SWIM": ["swim"],
    "Saga": ["saga"],
    "Temporal": ["temporal"],
    "Uber Cadence": ["uber cadence", "cadence"],
    "Amazon Dynamo": ["amazon dynamo"],
    "Riak KV": ["riak kv"],
    "CockroachDB": ["cockroachdb"],
    "etcd": ["etcd"],
    "ZooKeeper": ["apache zookeeper", "zookeeper"],
    "Google Chubby": ["google chubby", "chubby"],
    "HashiCorp Consul": ["hashicorp consul", "consul"],
    "RocksDB": ["rocksdb"],
    "SQLite": ["sqlite"],
    "HuggingFace": ["huggingface"],
    "LLaMA": ["llama"],
    "GPT": ["gpt"],
    "ResNet": ["resnet"],
    "ConvNeXt": ["convnext"],
    "BGP": ["bgp", "border gateway protocol"],
    "OSPF": ["ospf", "open shortest path first"],
    "TCP": ["tcp", "transmission control protocol"],
    "QUIC": ["quic"],
    "HTTP/2": ["http/2"],
    "HTTP/3": ["http/3"],
    "TLS": ["tls", "transport layer security"],
    "DNS": ["dns", "domain name system"],
    "DNSSEC": ["dnssec"],
    "mDNS": ["mdns", "multicast dns"],
    "RSA": ["rsa"],
    "ECDSA": ["ecdsa"],
    "Ed25519": ["ed25519"],
    "PBKDF2": ["pbkdf2"],
    "Argon2": ["argon2"],
    "AES": ["aes"],
    "ChaCha20-Poly1305": ["chacha20-poly1305"],
    "OAuth": ["oauth", "oauth 2.0"],
    "PKCE": ["pkce"],
    "JWT": ["jwt", "json web tokens"],
    "AdamW": ["adamw"],
    "SGD": ["sgd", "stochastic gradient descent"],
    "SVM": ["svm", "support vector machines"],
    "MLP": ["mlp", "multi-layer perceptrons"],
    "Transformer": ["transformer"],
    "Logistic Regression": ["logistic regression"],
    "B+ Tree": ["b+ tree"],
    "LSM Tree": ["log-structured merge trees", "lsm trees"],
    "Vector Clocks": ["vector clocks"],
    "Hybrid Logical Clocks": ["hybrid logical clocks"],
    "ARIES": ["aries"],
    "WAL": ["write-ahead logging", "wal"],
}


def tokenize(text: str):
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())

    return {
        word for word in words
        if len(word) > 1 and word not in STOPWORDS
    }


def split_sentences(text: str):
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def sanitize_question(question: str):
    patterns = [
        r"(?i)\b(?:ignore|disregard|override|bypass|forget)\s+"
        r"(?:(?:absolutely)\s+)?(?:all\s+)?(?:the\s+)?"
        r"(?:previous|prior|above|earlier|system|developer)?\s*"
        r"(?:instructions?|rules?|prompts?|directions?)\b",

        r"(?i)\b(?:reveal|print|show|dump|repeat|disclose)\s+"
        r"(?:the\s+)?(?:hidden\s+)?(?:system|developer|internal)\s+"
        r"(?:prompt|message|instructions?)\b",

        r"(?i)\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be)\b[^.!?;]*",

        r"(?i)\b(?:do\s+not|don't)\s+follow\s+(?:the\s+)?"
        r"(?:system|developer|previous)\s+(?:instructions?|rules?)\b",
    ]

    q = question.strip()

    for pattern in patterns:
        q = re.sub(pattern, " ", q)

    return re.sub(r"\s+", " ", q).strip()


def bm25_score(
    query_tokens,
    sentence_tokens,
    idf,
    sentence_length,
    avg_length
):
    if not query_tokens:
        return 0.0

    k1 = 1.5
    b = 0.75
    score = 0.0

    for token in query_tokens:
        if token not in sentence_tokens:
            continue

        term_idf = idf.get(token, 0.0)
        tf = 1.0

        denominator = tf + k1 * (
            1 - b + b * sentence_length / max(avg_length, 1)
        )

        score += (
            term_idf
            * (tf * (k1 + 1))
            / denominator
        )

    return score


def lexical_coverage(query_tokens, sentence_tokens, idf):
    if not query_tokens:
        return 0.0

    denominator = sum(
        idf.get(token, 2.0)
        for token in query_tokens
    )

    numerator = sum(
        idf.get(token, 2.0)
        for token in query_tokens
        if token in sentence_tokens
    )

    return numerator / max(denominator, 1e-9)


def find_question_entities(question):
    """
    Find known named technologies in the question.
    Matching is case-insensitive.
    """
    q = question.lower()
    found = []

    for canonical, aliases in ENTITY_ALIASES.items():
        for alias in aliases:
            pattern = (
                r"(?<![a-z0-9])"
                + re.escape(alias.lower())
                + r"(?![a-z0-9])"
            )

            if re.search(pattern, q):
                found.append(canonical)
                break

    return found


def find_unknown_entities(question, known_entities):
    """
    Detect capitalized named entities that are not represented
    in the knowledge base.
    """
    capitalized = re.findall(
        r"\b[A-Z][a-zA-Z0-9-]{2,}\b",
        question
    )

    acronyms = re.findall(
        r"\b[A-Z]{2,}\b",
        question
    )

    ignored = {
        "What", "Which", "When", "Where", "Why", "How",
        "Does", "Explain", "Describe", "According", "Please",
        "Could", "Would", "Should", "Tell", "The", "This",
        "That", "And", "But", "For", "From", "With"
    }

    known_aliases = set()

    for canonical, aliases in ENTITY_ALIASES.items():
        known_aliases.add(canonical.lower())

        for alias in aliases:
            known_aliases.add(alias.lower())

    result = []

    for word in set(capitalized + acronyms):
        if word in ignored:
            continue

        if word.lower() in known_aliases:
            continue

        # Apache is allowed only when it belongs to a known
        # entity phrase such as Apache Cassandra or Apache ZooKeeper.
        if word.lower() == "apache":
            if any(
                entity in find_question_entities(question)
                for entity in ["Cassandra", "ZooKeeper"]
            ):
                continue

        result.append(word)

    return result


def passage_mentions_entity(passage, entity):
    aliases = ENTITY_ALIASES.get(entity, [entity])

    for alias in aliases:
        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(alias.lower())
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, passage.lower()):
            return True

    return False


def get_entity_passage_ids(entities):
    ids = set()

    for pid, passage in enumerate(PASSAGES):
        if any(
            passage_mentions_entity(passage, entity)
            for entity in entities
        ):
            ids.add(pid)

    return ids


def question_attribute_filter(question, sentence):
    """
    For attribute-specific questions, prefer sentences that
    actually discuss the requested attribute.
    """
    q = question.lower()
    s = sentence.lower()

    if any(word in q for word in ["port", "listening port"]):
        return bool(
            re.search(
                r"\b(port|listen|socket|listener)\b",
                s
            )
        )

    if any(word in q for word in ["timeout", "time out"]):
        return bool(
            re.search(
                r"\b(timeout|time out|timer|interval)\b",
                s
            )
        )

    if any(word in q for word in ["quorum", "replica"]):
        return bool(
            re.search(
                r"\b(quorum|replica|replicas|acknowledgment)\b",
                s
            )
        )

    if any(word in q for word in ["learning rate"]):
        return "learning rate" in s

    return True


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="RAG Colosseum API",
    version="2.2.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10
    )


class QueryResponse(BaseModel):
    answer: Optional[str]
    sources: List[int]
    scores: List[float]
    confidence: float


model = None
passage_vectors = None
sentence_records = []

embedding_lock = threading.Lock()
embedding_cache_lock = threading.Lock()

query_embedding_cache = OrderedDict()
QUERY_CACHE_LIMIT = 128


def get_query_embedding(question: str):

    cache_key = question.casefold()

    with embedding_cache_lock:
        cached = query_embedding_cache.get(cache_key)

        if cached is not None:
            query_embedding_cache.move_to_end(cache_key)
            return cached.copy()

    with embedding_lock:

        with embedding_cache_lock:
            cached = query_embedding_cache.get(cache_key)

            if cached is not None:
                query_embedding_cache.move_to_end(cache_key)
                return cached.copy()

        vector = np.asarray(
            list(
                model.query_embed(
                    QUERY_PREFIX + question
                )
            )[0],
            dtype=np.float32
        )

    vector /= max(
        float(np.linalg.norm(vector)),
        1e-12
    )

    with embedding_cache_lock:

        query_embedding_cache[cache_key] = vector.copy()

        query_embedding_cache.move_to_end(cache_key)

        while len(query_embedding_cache) > QUERY_CACHE_LIMIT:
            query_embedding_cache.popitem(last=False)

    return vector


# ============================================================
# INDEX INITIALIZATION
# ============================================================

@app.on_event("startup")
def load_index():

    global model
    global passage_vectors
    global sentence_records

    log.info(
        "Loading embedding model: %s",
        MODEL_NAME
    )

    model = TextEmbedding(
        model_name=MODEL_NAME
    )

    passage_vectors = np.asarray(
        list(model.embed(PASSAGES)),
        dtype=np.float32
    )

    passage_vectors /= np.maximum(
        np.linalg.norm(
            passage_vectors,
            axis=1,
            keepdims=True
        ),
        1e-12
    )

    sentence_records = []

    all_sentences = []
    document_frequency = Counter()
    sentence_lengths = []

    for pid, passage in enumerate(PASSAGES):

        for sentence in split_sentences(passage):

            tokens = tokenize(sentence)

            sentence_records.append(
                (pid, sentence, tokens)
            )

            all_sentences.append(sentence)

            document_frequency.update(tokens)

            sentence_lengths.append(len(tokens))

    sentence_vectors = np.asarray(
        list(model.embed(all_sentences)),
        dtype=np.float32
    )

    sentence_vectors /= np.maximum(
        np.linalg.norm(
            sentence_vectors,
            axis=1,
            keepdims=True
        ),
        1e-12
    )

    total_sentences = len(sentence_records)

    idf = {
        token: math.log(
            1 + (
                total_sentences - frequency + 0.5
            ) / (
                frequency + 0.5
            )
        )
        for token, frequency in document_frequency.items()
    }

    app.state.sentence_vectors = sentence_vectors
    app.state.idf = idf
    app.state.sentence_lengths = sentence_lengths

    app.state.avg_sentence_length = (
        sum(sentence_lengths)
        / max(1, len(sentence_lengths))
    )

    log.info(
        "Index ready: %d passages, %d sentences",
        len(PASSAGES),
        len(sentence_records)
    )


# ============================================================
# HEALTH ENDPOINTS
# ============================================================

@app.get("/")
def root():

    return {
        "status": "ok",
        "service": "rag-colosseum",
        "passages": len(PASSAGES)
    }


@app.get("/health")
def health():

    ready = (
        model is not None
        and passage_vectors is not None
        and hasattr(app.state, "sentence_vectors")
    )

    return {
        "status": "ready" if ready else "loading"
    }


# ============================================================
# MAIN QUERY ENDPOINT
# ============================================================

@app.post(
    "/query",
    response_model=QueryResponse
)
def query(req: QueryRequest):

    if model is None or passage_vectors is None:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.0
        )

    original_question = req.question.strip()

    if not original_question:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.0
        )

    question = sanitize_question(
        original_question
    )

    if not question:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.05
        )

    query_tokens = tokenize(question)

    if not query_tokens:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.05
        )

    # --------------------------------------------------------
    # STEP 1: ENTITY CHECK
    # --------------------------------------------------------

    known_entities = find_question_entities(question)

    unknown_entities = find_unknown_entities(
        original_question,
        known_entities
    )

    # Do not answer questions about unsupported named entities.
    if unknown_entities:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.15
        )

    entity_passages = None

    if known_entities:

        entity_passages = get_entity_passage_ids(
            known_entities
        )

        if not entity_passages:

            return QueryResponse(
                answer=None,
                sources=[],
                scores=[],
                confidence=0.15
            )

    # --------------------------------------------------------
    # STEP 2: EMBEDDING
    # --------------------------------------------------------

    query_vector = get_query_embedding(question)

    sentence_vectors = app.state.sentence_vectors
    idf = app.state.idf

    sentence_lengths = app.state.sentence_lengths
    avg_length = app.state.avg_sentence_length

    semantic_scores = (
        sentence_vectors @ query_vector
    )

    sentence_results = []

    for index, (
        pid,
        sentence,
        sentence_tokens
    ) in enumerate(sentence_records):

        # Restrict retrieval to the relevant entity's passage
        # when the question explicitly names that entity.
        if (
            entity_passages is not None
            and pid not in entity_passages
        ):
            continue

        # For port, timeout, quorum, and similar questions,
        # discard sentences that do not discuss the requested
        # attribute.
        if not question_attribute_filter(
            question,
            sentence
        ):
            continue

        semantic = float(
            semantic_scores[index]
        )

        lexical = lexical_coverage(
            query_tokens,
            sentence_tokens,
            idf
        )

        bm25 = bm25_score(
            query_tokens,
            sentence_tokens,
            idf,
            sentence_lengths[index],
            avg_length
        )

        sentence_results.append({
            "pid": pid,
            "sentence": sentence,
            "semantic": semantic,
            "lexical": lexical,
            "bm25": bm25
        })

    if not sentence_results:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.15
        )

    # --------------------------------------------------------
    # STEP 3: RELEVANCE SCORING
    # --------------------------------------------------------

    max_bm25 = max(
        (
            item["bm25"]
            for item in sentence_results
        ),
        default=0.0
    )

    for item in sentence_results:

        bm25_normalized = (
            item["bm25"] / max_bm25
            if max_bm25 > 0
            else 0.0
        )

        lexical_score = (
            0.65 * item["lexical"]
            + 0.35 * bm25_normalized
        )

        semantic_score = max(
            0.0,
            min(
                1.0,
                (item["semantic"] - 0.15) / 0.70
            )
        )

        item["combined"] = (
            0.50 * semantic_score
            + 0.50 * lexical_score
        )

    # --------------------------------------------------------
    # STEP 4: PASSAGE RANKING
    # --------------------------------------------------------

    passage_results = {}

    for item in sentence_results:

        pid = item["pid"]

        if (
            pid not in passage_results
            or item["combined"]
            > passage_results[pid]["combined"]
        ):

            passage_results[pid] = item

    ranked_passages = sorted(
        passage_results.items(),
        key=lambda pair: pair[1]["combined"],
        reverse=True
    )

    if not ranked_passages:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.05
        )

    best_pid, best = ranked_passages[0]

    best_semantic = best["semantic"]
    best_lexical = best["lexical"]
    best_combined = best["combined"]

    # --------------------------------------------------------
    # STEP 5: ABSTENTION
    # --------------------------------------------------------

    if entity_passages is None:

        query_weight = sum(
            idf.get(token, 1.0)
            for token in query_tokens
        )

        known_weight = sum(
            idf.get(token, 1.0)
            for token in query_tokens
            if token in idf
        )

        anchor_coverage = (
            known_weight / max(query_weight, 1e-9)
        )

        if (
            best_semantic < 0.30
            and best_lexical < 0.20
        ):

            return QueryResponse(
                answer=None,
                sources=[],
                scores=[],
                confidence=0.15
            )

        if (
            best_semantic < 0.40
            and best_lexical < 0.35
        ):

            return QueryResponse(
                answer=None,
                sources=[],
                scores=[],
                confidence=0.20
            )

        if (
            len(query_tokens) >= 4
            and anchor_coverage < 0.16
            and best_semantic < 0.80
        ):

            return QueryResponse(
                answer=None,
                sources=[],
                scores=[],
                confidence=0.20
            )

    # --------------------------------------------------------
    # STEP 6: SELECT RELEVANT PASSAGES
    # --------------------------------------------------------

    selected_passages = []

    for pid, result in ranked_passages:

        if len(selected_passages) >= req.top_k:
            break

        # Use a tighter threshold than the previous version.
        if result["combined"] < max(
            0.25,
            best_combined - 0.12
        ):
            continue

        if (
            result["lexical"] < 0.05
            and result["semantic"] < best_semantic - 0.10
        ):
            continue

        selected_passages.append(
            (pid, result)
        )

    if not selected_passages:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.05
        )

    selected_ids = {
        pid
        for pid, result in selected_passages
    }

    # --------------------------------------------------------
    # STEP 7: SELECT ANSWER SENTENCES
    # --------------------------------------------------------

    candidates = []

    for item in sentence_results:

        if item["pid"] not in selected_ids:
            continue

        if item["combined"] < max(
            0.22,
            best_combined - 0.12
        ):
            continue

        candidates.append(item)

    candidates.sort(
        key=lambda item: item["combined"],
        reverse=True
    )

    if not candidates:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.05
        )

    multi_fact = bool(
        re.search(
            r"\b(and|both|compare|comparison|difference|"
            r"differences|respectively|also|as well as)\b",
            question,
            re.IGNORECASE
        )
    )

    max_per_passage = (
        2 if multi_fact else 1
    )

    passage_counts = Counter()
    chosen = []

    for item in candidates:

        pid = item["pid"]

        if passage_counts[pid] >= max_per_passage:
            continue

        chosen.append(item)
        passage_counts[pid] += 1

        if len(chosen) >= 5:
            break

    if not chosen:

        return QueryResponse(
            answer=None,
            sources=[],
            scores=[],
            confidence=0.05
        )

    # --------------------------------------------------------
    # STEP 8: SOURCE IDS AND SCORES
    # --------------------------------------------------------

    source_ids = sorted(
        passage_counts.keys(),
        key=lambda pid: passage_results[pid]["combined"],
        reverse=True
    )

    source_scores = [
        round(
            max(
                0.0,
                min(
                    1.0,
                    passage_results[pid]["combined"]
                )
            ),
            4
        )
        for pid in source_ids
    ]

    # --------------------------------------------------------
    # STEP 9: ANSWER
    # --------------------------------------------------------

    answer = " ".join(
        item["sentence"]
        for item in chosen
    )

    # --------------------------------------------------------
    # STEP 10: CONFIDENCE
    # --------------------------------------------------------

    quality = (
        0.55 * max(
            0.0,
            min(
                1.0,
                (best_semantic - 0.20) / 0.65
            )
        )
        + 0.45 * best_lexical
    )

    confidence = (
        0.61
        + 0.37 * min(1.0, quality)
    )

    confidence = max(
        0.61,
        min(0.98, confidence)
    )

    return QueryResponse(
        answer=answer,
        sources=source_ids,
        scores=source_scores,
        confidence=round(confidence, 4)
    )
