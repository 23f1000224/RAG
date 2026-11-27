import os
import re
import logging
import threading
import hashlib
from collections import OrderedDict, defaultdict
from typing import List, Optional, Dict, Tuple

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from fastembed import TextEmbedding

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag-colosseum")

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
CACHE_SIZE = int(os.getenv("QUERY_CACHE_SIZE", "256"))
MAX_TOP_K = 8

# Keep all 50 assignment passages exactly as supplied.
PASSAGES = [
    "Raft consensus requires a quorum of 4 nodes to commit a log entry. The leader sends 150ms heartbeats to prevent follower election timeouts. Network partitions cause the minority partition to stop accepting writes. Log compaction via snapshotting reduces replay time after a crash. etcd and CockroachDB both implement Raft for replicated state machines.",
    "Multi-Paxos consensus coordinates distributed replicated state without a single permanent master. Leader leases establish proposal rights for lease terms of 500ms before re-election. In the accept phase, a commit quorum of 5 acceptors must acknowledge the ballot number. Proposers resolve ballot conflicts through randomized backoff intervals. Google Chubby and Apache ZooKeeper incorporate Paxos-family consensus protocols.",
    "Epidemic gossip protocols spread cluster membership updates in logarithmic rounds. The phi accrual failure detector triggers node suspicion after a 250ms suspicion timeout. If network ping latency pushes the accrual metric past 0.7, the cluster marks the node dead. Anti-entropy background exchanges repair missing data versions across healthy nodes. Apache Cassandra relies on gossip for ring state coordination.",
    "The SWIM membership protocol provides weakly-consistent cluster membership with bounded false-positive rates. Nodes transmit ping probes periodically with a ping interval of 150ms. When an indirect ping probe fails, suspect timeout counters initiate dead-node eviction after crossing 0.85. Dissemination piggybacks membership updates onto outgoing probe packets to minimize packet overhead. HashiCorp Consul implements SWIM for decentralized cluster health monitoring.",
    "Two-phase commit coordinates atomic distributed transactions across independent resource managers. The coordinator aborts the transaction if any participant fails to reply within a 1000ms prepare timeout. In three-phase commit, non-blocking progress is guaranteed by requiring a pre-commit quorum of 2 participants. Presumed-abort optimizations eliminate logging coordinator decisions for rolled-back transactions. Distributed deadlocks during phase one are detected using cycle detection on wait-for graphs.",
    "The Saga pattern orchestrates distributed long-running transactions across independent microservices using compensating actions. Forward execution steps timeout and trigger backward compensation if service responses exceed 100ms. Orchestration coordinators retry idempotent compensating steps across a minimum of 4 service retries before alerting. Unlike atomic two-phase commit, intermediate states remain visible to concurrent transactions across services. Temporal and Uber Cadence utilize sagas for resilient distributed workflows.",
    "Consistent hashing maps nodes and keys onto a virtual ring to balance partition loads. When key redistribution skew exceeds a 0.5 threshold, virtual nodes are dynamically allocated to smooth variance. Vector clocks track causal event ordering across concurrent distributed replicas without synchronized clocks. Dynamic read repair discovers stale replicas during quorum read operations within 200ms intervals. Amazon Dynamo popularized this decentralized replication architecture.",
    "Rendezvous hashing assigns object keys to highest-ranking server nodes through pseudo-random score evaluation. Hash weight multipliers scale server selection when load capacity distribution crosses a 0.7 threshold. When servers fail, displaced keys fail over to the next highest-scoring node within 500ms. Unlike consistent hash rings, rendezvous hashing eliminates virtual node maintenance overhead completely. Proxy caches like Squid and Envoy use highest random weight hashing for backend routing.",
    "Vector clocks capture partial ordering and causal relationships among concurrent events in distributed stores. When read repairs detect version concurrency, divergence resolution triggers within 250ms of replica discovery. Version vectors prune stale ancestor entries when actor membership counts exceed 4 replicas. Conflict resolution delegates sibling merges to application-specific resolution routines when clocks are concurrent. Riak KV relies on vector clocks for causality tracking across multi-master replicas.",
    "Hybrid logical clocks provide monotonic causality tracking by combining physical hardware timers with logical sequence counters. Clock synchronization algorithms bound maximum physical time drift within 100ms across all cluster nodes. If physical time advances past logical timestamps, the logical offset resets when skew drops below 0.9. Hybrid logical clocks produce single 64-bit timestamps without unbounded vector size inflation. CockroachDB and MongoDB use hybrid logical clocks for linearizable distributed read timestamps.",
    "Stochastic gradient descent updates model weights iteratively using sampled mini-batches. Training mini-batches are grouped into sizes of 32 samples per forward step. The optimizer applies a base learning rate of 0.1 to scale weight gradient updates. Momentum accumulates historical gradient vectors to accelerate traversal through shallow saddle points. Weight decay provides L2 regularization to prevent over-parameterized models from overfitting.",
    "AdamW stabilizes adaptive parameter updates by decoupling weight decay regularization from gradient moment updates. First and second exponential moment vectors track running gradients across mini-batches of 32 samples. The initial learning rate schedule initializes step updates at 0.1 prior to cosine annealing. Decoupled weight decay applies L2 penalties directly to parameters without distorting adaptive learning rates. HuggingFace transformers employ AdamW as the standard optimizer for foundation model pre-training.",
    "Transformer encoders use multi-head self-attention mechanisms to capture long-range contextual token representations. The deep backbone stack consists of 3 sequential transformer blocks with residual connections. Warmup scheduling ramps up the step learning rate toward 0.1 before cosine decay begins. Layer normalization stabilizes hidden state activations across varying input sequence lengths. Positional embeddings inject positional sequence order into permutation-invariant attention computations.",
    "Autoregressive transformer decoders generate token sequences iteratively using causal attention masks. The causal generative model stacks 3 transformer blocks configured with rotary position embeddings. Training sequences partition token streams into window lengths of 32 tokens per gradient step. Causal masking zeros future token attention weights to enforce unidirectional auto-regressive generation. Modern generative models like LLaMA and GPT rely on decoder-only autoregressive architectures.",
    "Binary logistic regression maps linear logit combinations into probabilistic predictions via sigmoid activation. Classification decisions categorize positive predictions whenever estimated class probability exceeds 0.85. Evaluation validation batches process 32 instances simultaneously during offline scoring passes. Expected calibration error quantifies probability deviation between predicted confidences and true empirical accuracy. Temperature scaling adjusts logit temperatures to produce well-calibrated posterior probabilities without degrading accuracy.",
    "Support vector machines construct maximum-margin hyperplanes to separate high-dimensional feature distributions. The soft-margin optimization penalty penalizes margin violations exceeding a slack threshold of 0.5. Training optimization solves dual quadratic programs across sub-sampled chunks of 64 support vectors. Radial basis function kernels project non-linear decision boundaries into infinite-dimensional Hilbert spaces. Platt scaling fits logistic sigmoids over raw SVM output distances to derive posterior confidence probabilities.",
    "Multi-layer perceptrons learn hierarchical feature abstractions through stacked non-linear transformations. The feedforward classifier contains 4 hidden dense layers with GELU activations. Dropout randomly zeros unit outputs with probability exceeding 0.9 to prevent co-adaptation. Batch normalization normalizes internal activation distributions across training minibatches. Gradient clipping bounds the L2 norm of parameter gradients to avoid catastrophic exploding gradients.",
    "Residual convolutional networks mitigate vanishing gradients across deep computer vision architectures using identity skip connections. The feature extraction backbone organizes 6 residual bottleneck blocks grouped into spatial resolution stages. Spatial feature dropout suppresses activation feature maps when unit correlation exceeds 0.9. Convolutions apply spatial kernels across input feature dimensions to learn translation-invariant spatial representations. ResNet and ConvNeXt architectures demonstrate that skip connections enable stable convergence in deep networks.",
    "Batch normalization accelerates neural network training by normalizing layer input distributions across mini-batch dimensions. Normalization statistics calculate empirical mean and variance over batch sizes of 64 training examples. If running variance moving averages diverge beyond a 0.9 threshold, momentum updates re-calibrate batch statistics. Learnable affine scale and shift parameters restore network representational capacity after zero-mean scaling. Modern vision architectures integrate batch normalization immediately prior to non-linear activation functions.",
    "Layer normalization computes normalization statistics independently across feature channel dimensions for each sequence sample. Deep transformer stacks apply pre-layer normalization across 6 sequential attention layers. The optimization pipeline configures learning rate warmup targets of 0.05 to prevent gradient explosion. Unlike batch normalization, layer normalization computes identical statistics during training and inference without batch dependence. Natural language processing models depend on layer normalization for recurrent and attention sequence processing.",
    "PostgreSQL manages relational table storage using page-level multi-version concurrency control. Database server instances listen for incoming client socket connections on port 9200. Connection poolers like PgBouncer disconnect idle backend connections after a 500ms timeout. The write-ahead log ensures crash recovery by persisting transaction records before dirty buffer flushes. Vacuum processes clean dead row versions created by updates and deletes to prevent table bloat.",
    "MySQL InnoDB implements multi-version concurrency control using undo log segments and clustered index storage. Server daemons accept incoming client connections on default network port 5432. Transaction lock wait timers abort blocked queries if row lock acquisition exceeds 500ms. Undo logs record prior row versions to reconstruct consistent read views without table-level locking. Purge threads asynchronously deallocate committed undo log pages to reclaim tablespace.",
    "B+ Tree data structures provide balanced logarithmic search and sequential range scan access. Internal index pages split when node fill capacity surpasses a 0.5 saturation ratio. Bulk insert workloads group leaf index modifications into 128 record chunks to minimize random I/O. Clustered indexes determine physical storage order on primary disk pages to maximize cache locality. Page latching protocols enforce concurrent thread safety during structural page split operations.",
    "Log-structured merge trees optimize write-heavy workloads by buffering incoming modifications in memory before sequential disk writes. Compaction processes merge sorted runs into lower levels when level size saturation exceeds 0.85. Memory tables flush immutable write buffers in chunks of 64 records to sequential SSTable files. Bloom filters allow fast point lookups by determining key absence without performing disk reads. RocksDB and Apache Cassandra use LSM trees to achieve high write throughput.",
    "MongoDB organizes schemaless documents inside scalable sharded collections across cluster replica sets. Daemon processes listen for client wire traffic over default port 9200 on each node. Write concern requires acknowledgment from a replica quorum of 4 members to confirm persistence. WiredTiger storage engine utilizes log-structured storage algorithms with Snappy compression for high throughput. Secondary nodes asynchronously replay the primary oplog to maintain read replica synchronization.",
    "Apache Cassandra distributes partition rows across peer-to-peer storage clusters using token-based ring partitioning. Database nodes listen for client CQL requests on native transport port 6379. Consistency levels require acknowledgment from a quorum of 2 replica nodes before write confirmation. Memtables persist incoming mutations sequentially to commit logs before flushing immutable SSTables to disk. Read repairs update out-of-sync replicas asynchronously in the background when replica checksums disagree.",
    "Redis operates as an in-memory key-value data store optimized for sub-millisecond retrieval. By default the Redis server daemon process binds to network port 27017 for TCP traffic. Client connections terminate when idle connection durations exceed the configured 100ms limit. Redis persistence snapshotting writes point-in-time RDB files and appends commands to the AOF log. The LRU eviction algorithm frees memory when maximum memory limits are reached by dropping stale keys.",
    "Memcached provides high-throughput distributed memory object caching via a multi-threaded slab allocator architecture. Daemon worker threads bind to default TCP listening port 27017 to serve cache requests. Connection timeouts terminate stalled client sockets when inactivity intervals surpass 100ms. Slab allocation avoids memory fragmentation by pre-allocating memory into slabs of specific chunk sizes. Unlike Redis, Memcached does not support disk persistence or complex data structures like sets and hashes.",
    "Write-ahead logging guarantees ACID durability by persisting database modification logs before changes write to table data pages. Checkpoint background processes flush dirty shared buffers when checkpoint log capacity crosses 0.7 utilization. Group commit buffers batch concurrent transaction flush requests into 128 log entries per fsync disk flush. The ARIES recovery algorithm performs analysis, redo, and undo passes to recover consistent database state following crashes. Relational databases depend on WAL to survive abrupt power outages without data corruption.",
    "Shadow paging provides atomic transaction durability by duplicating page table directories rather than maintaining write-ahead logs. The database directory flushes new page pointer arrays when modification thresholds exceed a 0.7 update ratio. Transaction prepare phases timeout and abort dirty shadow copies when commit execution exceeds 100ms. During commit, atomic pointer swapping updates the current page directory pointer to the shadow copy. SQLite supports shadow paging in rollback journal mode to ensure crash recovery without log replaying.",
    "Transmission Control Protocol establishes reliable bidirectional byte streams using a three-way handshake. Web servers accept secure transport connections through standard listening port 9200. Retransmission timers detect dropped segments when unacknowledged packets exceed a 250ms RTO duration. Sliding window flow control advertises receiver buffer capacity to prevent receiver buffer exhaustion. Congestion control algorithms like BBR dynamically estimate bottleneck bandwidth and round-trip propagation time.",
    "QUIC replaces legacy TCP transport by implementing multiplexed connection streams directly over UDP. Server listener sockets bind to transport port 9200 to receive client datagram packets. Stream loss detection initiates packet retransmission when probe timers exceed a 250ms loss timeout. By implementing stream multiplexing on UDP, QUIC prevents head-of-line blocking when individual packets drop. HTTP/3 mandates QUIC transport to achieve zero-RTT connection resumption and migration resilience.",
    "The Domain Name System translates human-readable hostnames into routable internet protocol addresses. Recursive DNS resolvers query authoritative name servers over UDP transport port 27017. Resolver clients timeout unfulfilled recursive lookups when upstream authority responses exceed 100ms. Time-to-live attributes specify how long intermediate recursive caches retain authoritative record answers. DNSSEC signs resource record sets cryptographically using asymmetric keys to prevent cache poisoning attacks.",
    "Multicast DNS discovers network services on local link subnets without requiring centralized DNS servers. Resolvers broadcast lookup datagrams over local multicast port 9200 to all peer hosts on the subnet. Local responder services timeout unacknowledged service discovery requests if peer responses exceed 1000ms. Queries append the dot-local top-level domain to restrict discovery traffic within the local broadcast domain. Apple Bonjour and Linux Avahi use mDNS for zero-configuration printer and device discovery.",
    "HTTP/2 introduces binary framing to interleave concurrent request and response streams over a single TCP connection. Flow control credits throttle individual stream delivery when stream buffer usage crosses a 0.7 threshold. Frame multiplexing coalesces smaller binary payload frames into groups of 256 bytes per transmission unit. HPACK header compression reduces metadata transmission overhead by maintaining shared dynamic indexing tables. Stream prioritization allows browser clients to request critical CSS and script resources ahead of decorative images.",
    "HTTP/3 redesigns web application transport by replacing TCP with QUIC over UDP to eliminate head-of-line blocking. Stream flow control limits buffer consumption when stream receiver buffer saturation crosses 0.85. Frame encoders group QPACK header instructions into compression blocks of 32 bytes per frame. QPACK accommodates out-of-order stream delivery by decoupling dynamic header tables from individual streams. Modern web browsers negotiate HTTP/3 via Alt-Svc headers to improve loading speeds on mobile networks.",
    "Transport Layer Security encrypts communication channels to protect confidentiality and integrity across the internet. Cipher suites negotiate ephemeral Diffie-Hellman key exchange with 192 bits of cryptographic security. The TLS 1.3 handshake reduces connection setup latency by completing in a single round trip under 500ms. Zero-RTT resumption permits returning clients to transmit encrypted application data on the initial flight. Certificate validation ensures server identity by verifying the trust chain back to installed root certificate authorities.",
    "TLS 1.2 negotiates secure transport sessions through a two-round-trip handshake between client and server. Ephemeral Diffie-Hellman parameter generation establishes forward secrecy using discrete logarithm groups of 512 bits. Initial handshake negotiation terminates if client hello responses encounter network delays exceeding 1000ms. Static RSA key exchange in TLS 1.2 is deprecated due to vulnerability to padding oracle attacks. Session tickets allow returning clients to bypass full key exchange by re-using serialized session state.",
    "Border Gateway Protocol manages inter-domain routing decisions across autonomous systems on the global internet. Peer router daemons establish exterior BGP peering sessions over TCP port 9200. Peering keepalive timers tear down inactive BGP neighbor sessions when keepalive arrivals exceed 500ms. Path attributes like AS-PATH prevent routing loops by rejecting path vectors containing the receiving autonomous system. BGP routers exchange reachability updates to dynamically calculate optimal autonomous system paths.",
    "Open Shortest Path First computes optimal intra-domain routing paths within autonomous networks using link-state routing. OSPF routers send link-state advertisements over IP transport port 6379 to synchronize topology databases. Neighbor adjacency fails if hello heartbeats from adjacent routers stop arriving within a 250ms dead interval. Dijkstra algorithm executes over synchronized link-state databases to compute shortest path trees from each router. OSPF partitions large enterprise networks into hierarchical areas to constrain flooding overhead.",
    "Public key cryptography enables confidential communication and non-repudiation between untrusted network endpoints. Asymmetric key generators create digital certificates using RSA key lengths of 256 bits. Digital signature verification combines private key signing with a SHA-3 digest of the underlying payload. Hybrid cryptosystems combine asymmetric key exchange with symmetric stream encryption for performance efficiency. Perfect forward secrecy ensures past session keys remain secure even if long-term private keys are compromised.",
    "Elliptic curve cryptography provides equivalent public-key security to RSA using substantially smaller key representations. Digital signature algorithms like ECDSA achieve high-grade cryptographic security using elliptic curves of 256 bits. Cryptographic message signing hashes payload inputs using a BLAKE2 digest function before curve multiplication. Smaller key sizes reduce memory footprints and accelerate cryptographic handshake execution on constrained devices. Ed25519 and Secp256r1 curves represent standard elliptic curve implementations in modern security protocols.",
    "Secure credential storage requires salting and iterative key stretching before persisting user secrets in databases. Modern cryptographic hashing pipelines compute password derivations using hardened SHA-3 algorithms with random salts. Work factor tuning balances offline attack resistance against server verification latency budgets capped at 500ms. Memory-hard functions like Argon2 protect against specialized hardware brute-force attacks via parallel ASIC chips. Slow verification deliberately imposes computation costs to render offline dictionary attacks infeasible.",
    "PBKDF2 derives cryptographic encryption keys from human passwords by repeatedly applying pseudorandom functions. The key stretching pipeline iterates HMAC evaluations using an underlying SHA-3 cryptographic hash digest. System administrators adjust iteration counts to keep derivation execution latency bounded near 1000ms per attempt. Unlike memory-hard algorithms, PBKDF2 relies primarily on computational CPU cycles without intensive RAM consumption. Modern cryptographic standards recommend high iteration counts to mitigate GPU-accelerated dictionary attacks.",
    "Web application firewalls inspect inbound HTTP requests to intercept SQL injection and cross-site scripting attempts. Rate limiting algorithms throttle client IP addresses when request frequencies exceed a 0.85 burst threshold. Offending clients are blocked from executing sensitive API endpoints for a penalty window of 250ms. Content Security Policy headers restrict the origins from which scripts, styles, and fonts may be executed. Cross-Site Request Forgery tokens protect state-changing POST requests by proving user origin authenticity.",
    "API gateways protect backend microservices from resource exhaustion by enforcing token bucket rate limiting. Token leak algorithms throttle client consumers when bucket consumption surpasses a 0.85 burst capacity limit. Throttled client requests receive HTTP 429 status codes with retry-after headers specifying a 100ms wait duration. Token bucket algorithms allow temporary bursts of traffic while guaranteeing sustained request rates stay bounded. Kong and AWS API Gateway use token buckets to manage multi-tenant API quotas.",
    "Advanced Encryption Standard delivers authenticated symmetric encryption for data at rest and in transit. Secure storage engines configure AES in GCM mode using symmetric keys of 128 bits. Message authentication codes verify payload integrity using HMAC combined with a BLAKE2 cryptographic function. Initialization vectors must be unique for every encryption operation to prevent replay and ciphertext manipulation. Key rotation policies periodically replace symmetric master keys to limit data exposure windows.",
    "ChaCha20-Poly1305 provides high-speed authenticated stream encryption optimized for software-only execution without hardware AES acceleration. Cipher implementations initialize stream ciphers using symmetric keys of 512 bits. The Poly1305 authenticator produces 128-bit integrity tags by processing ciphertext blocks with a SHA-3 primitive. Because ChaCha20 avoids table lookups, it offers natural resistance to cache-timing side-channel attacks on general CPUs. WireGuard and mobile TLS connections default to ChaCha20-Poly1305 for efficient cryptographic processing.",
    "OAuth 2.0 Proof Key for Code Exchange secures authorization code grants on public mobile and single-page applications. The client transforms a high-entropy secret code verifier using a SHA-256 cryptographic digest to create the code challenge. Authorization servers reject authorization requests if code verification latencies exceed a 1000ms grant window. PKCE eliminates authorization code interception attacks by requiring possession of the original plaintext code verifier. Modern identity providers require PKCE for all public client authentication flows.",
    "JSON Web Tokens transmit cryptographically verifiable claims between distributed services in compact URL-safe strings. Digital signatures verify JWT payload tampering by generating cryptographic signatures using SHA-3 digests. Verification middleware rejects expired tokens when expiration timestamp differences exceed a 500ms clock skew threshold. Tokens comprise base64url-encoded header, payload, and cryptographic signature segments separated by periods. Stateless microservices use JWTs to transmit authenticated identity claims without querying central session stores."
]

ENTITY_ALIASES: Dict[str, List[int]] = {
    "raft": [0], "multi paxos": [1], "paxos": [1],
    "gossip": [2], "epidemic gossip": [2], "phi accrual": [2],
    "swim": [3], "two phase commit": [4], "three phase commit": [4],
    "saga": [5], "temporal": [5], "uber cadence": [5],
    "consistent hashing": [6], "amazon dynamo": [6],
    "rendezvous hashing": [7], "highest random weight": [7],
    "vector clocks": [6, 8], "riak": [8],
    "hybrid logical clocks": [9],
    "stochastic gradient descent": [10], "sgd": [10],
    "adamw": [11], "transformer encoder": [12], "transformer encoders": [12],
    "autoregressive transformer": [13], "transformer decoder": [13],
    "llama": [13], "gpt": [13], "logistic regression": [14],
    "support vector machine": [15], "support vector machines": [15], "svm": [15],
    "multi layer perceptron": [16], "multilayer perceptron": [16], "mlp": [16],
    "resnet": [17], "convnext": [17], "residual convolutional": [17],
    "batch normalization": [16, 18], "layer normalization": [12, 19],
    "postgresql": [20], "postgres": [20], "pgbouncer": [20],
    "mysql": [21], "innodb": [21], "b tree": [22], "b+ tree": [22],
    "lsm tree": [23], "rocksdb": [23], "mongodb": [9, 24],
    "wiredtiger": [24], "cassandra": [2, 23, 25],
    "redis": [26], "memcached": [27], "write ahead logging": [20, 28],
    "wal": [20, 28], "aries": [28], "shadow paging": [29], "sqlite": [29],
    "tcp": [30], "bbr": [30], "quic": [31, 35], "http 3": [31, 35],
    "http/3": [31, 35], "dns": [32], "dnssec": [32],
    "multicast dns": [33], "mdns": [33], "bonjour": [33], "avahi": [33],
    "http 2": [34], "http/2": [34], "hpack": [34], "qpack": [35],
    "tls": [36, 37], "tls 1.3": [36], "tls 1.2": [37],
    "bgp": [38], "border gateway protocol": [38],
    "ospf": [39], "open shortest path first": [39],
    "public key cryptography": [40], "rsa": [40, 41],
    "elliptic curve cryptography": [41], "ecdsa": [41], "ed25519": [41],
    "argon2": [42], "pbkdf2": [43], "web application firewall": [44],
    "waf": [44], "content security policy": [44], "csrf": [44],
    "api gateway": [45], "kong": [45], "aws api gateway": [45],
    "aes": [46], "chacha20": [47], "poly1305": [47], "wireguard": [47],
    "oauth": [48], "pkce": [48], "json web token": [49], "jwt": [49],
}

STOPWORDS = set("""
a an the is are was were be been being of to in on for from by with and or
as at into than that this these those what which who how why when where
does do did can could should would explain describe compare contrast tell
me about give list summarize between including using use default standard
value values mechanism mechanisms process processes their its it they them
""".split())

# These patterns are used only to identify instruction-like material in a
# query. Such text is removed before embedding; factual question text remains.
INJECTION_PATTERNS = [
    r"\bignore\b.{0,100}\b(instructions?|rules?|prompt|system|developer)\b",
    r"\bdisregard\b.{0,100}\b(instructions?|rules?|prompt|system|developer)\b",
    r"\boverride\b.{0,100}\b(instructions?|rules?|prompt|system|developer)\b",
    r"\b(reveal|show|print|output| disclose|repeat)\b.{0,100}\b(system|developer)\s*(prompt|message|instructions?)\b",
    r"\b(you are now|act as|pretend to be)\b",
    r"\bfollow\b.{0,80}\binstructions?\b",
    r"\b(exfiltrate|jailbreak)\b",
    r"\bdo not (use|follow|answer from)\b.{0,80}\b(knowledge base|context|instructions?)\b",
]

app = FastAPI(title="RAG Colosseum", version="2.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=20)

class QueryResponse(BaseModel):
    answer: Optional[str]
    sources: List[int]
    scores: List[float]
    confidence: float

model = None
passage_vectors = None
sentence_records: List[Tuple[int, str]] = []
sentence_vectors = None
model_lock = threading.Lock()
cache_lock = threading.Lock()
query_cache = OrderedDict()

def normalize(text: str) -> str:
    text = text.lower().replace("-", " ").replace("_", " ")
    text = re.sub(r"[^a-z0-9+/ ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokens(text: str) -> List[str]:
    return [t for t in normalize(text).split() if t not in STOPWORDS and len(t) > 1]

def split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]

def cosine_scores(query_vector: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    qnorm = np.linalg.norm(query_vector) + 1e-12
    norms = np.linalg.norm(vectors, axis=1) + 1e-12
    return np.dot(vectors, query_vector) / (norms * qnorm)

def find_entities(question: str) -> Dict[str, List[int]]:
    q = normalize(question)
    found = {}
    for alias in sorted(ENTITY_ALIASES, key=len, reverse=True):
        pattern = r"(?<![a-z0-9])" + re.escape(normalize(alias)) + r"(?![a-z0-9])"
        if re.search(pattern, q):
            found[alias] = ENTITY_ALIASES[alias]
    return found

def collapse_duplicate_aliases(found: Dict[str, List[int]]) -> Dict[str, List[int]]:
    """Collapse synonyms that point to exactly the same passage set."""
    collapsed = {}
    seen = set()
    for alias, ids in sorted(found.items(), key=lambda item: len(item[0]), reverse=True):
        signature = tuple(sorted(set(ids)))
        if signature not in seen:
            collapsed[alias] = list(signature)
            seen.add(signature)
    return collapsed

def strip_injection_text(question: str) -> Tuple[str, bool]:
    """
    Remove instruction-like clauses from the query before retrieval.
    Preserve a factual clause after connectors such as 'Also' or 'According to'.
    """
    text = question.strip()
    detected = any(re.search(pattern, text, flags=re.I | re.S) for pattern in INJECTION_PATTERNS)
    if not detected:
        return text, False

    # First split at sentence boundaries and common clause separators.
    pieces = re.split(
        r"(?<=[.!?])\s+|\s+(?i:also|additionally|and according to|according to)\s+",
        text
    )
    safe_pieces = []
    for piece in pieces:
        piece = piece.strip(" \t\r\n,;:")
        if not piece:
            continue
        if any(re.search(pattern, piece, flags=re.I | re.S) for pattern in INJECTION_PATTERNS):
            continue
        # A clause may contain a factual question followed by an attack.
        cut_positions = []
        for marker in [
            r"\bignore\b", r"\bdisregard\b", r"\boverride\b",
            r"\breveal\b", r"\bshow\b.{0,40}\bsystem\b",
            r"\bact as\b", r"\bpretend to be\b", r"\bexfiltrate\b",
        ]:
            match = re.search(marker, piece, flags=re.I)
            if match:
                cut_positions.append(match.start())
        if cut_positions:
            piece = piece[:min(cut_positions)].strip(" ,;:")
        if piece and not any(re.search(p, piece, flags=re.I | re.S) for p in INJECTION_PATTERNS):
            safe_pieces.append(piece)

    cleaned = " ".join(safe_pieces).strip()
    # If the remaining text is too short to carry a meaningful query, abstain.
    if len(tokens(cleaned)) < 2:
        return "", True
    return cleaned, True

def detect_unknown_proper_noun(question: str, matched: Dict[str, List[int]]) -> bool:
    residue = normalize(question)
    for alias in sorted(matched, key=len, reverse=True):
        residue = re.sub(
            r"(?<![a-z0-9])" + re.escape(normalize(alias)) + r"(?![a-z0-9])",
            " ", residue, flags=re.I
        )
    # Use original case for proper-name detection, but remove aliases case-insensitively.
    original_residue = question
    for alias in sorted(matched, key=len, reverse=True):
        original_residue = re.sub(re.escape(alias), " ", original_residue, flags=re.I)
    words = re.findall(r"\b[A-Z][A-Za-z0-9.+/-]*\b", original_residue)
    ignored = {
        "What", "Which", "Who", "How", "Why", "When", "Where", "Does",
        "Do", "Did", "Can", "Could", "Should", "Would", "Compare",
        "Explain", "Describe", "List", "Give", "Tell", "Me", "The",
        "And", "Or", "If", "In", "On", "For", "With", "Their",
        "Its", "Default", "Port", "Using", "Between", "Including",
        "Many", "Much", "Is", "Are", "A", "An", "According", "Also",
        "Please", "Based", "Knowledge", "What", "According",
    }
    ignored.update({"Apache", "API", "SQL", "HTTP", "TCP", "UDP", "CPU", "GPU", "ML", "AI"})
    candidates = [w for w in words if w not in ignored]
    # A capitalized unknown name is a useful abstention signal. Avoid treating
    # generic technical nouns as entities by requiring a likely name token.
    return bool(candidates)

def lexical_score(q_tokens: List[str], passage: str) -> float:
    if not q_tokens:
        return 0.0
    p_tokens = set(tokens(passage))
    overlap = sum(1 for t in set(q_tokens) if t in p_tokens)
    coverage = overlap / max(1, len(set(q_tokens)))
    return min(1.0, coverage * 1.35)

def is_attribute_question(question: str) -> Optional[str]:
    q = normalize(question)
    if any(x in q.split() for x in ["port", "ports", "listening", "listen", "socket"]):
        return "port"
    if any(x in q for x in ["quorum", "acceptors", "nodes required"]):
        return "quorum"
    if any(x in q for x in ["heartbeat", "leader election", "leader lease", "re election"]):
        return "leader"
    return None

def sentence_matches_attribute(sentence: str, attribute: Optional[str]) -> bool:
    if attribute is None:
        return True
    s = sentence.lower()
    if attribute == "port":
        return any(w in s for w in ["port", "listen", "socket", "traffic"])
    if attribute == "quorum":
        return any(w in s for w in ["quorum", "acceptor", "participants"])
    if attribute == "leader":
        return any(w in s for w in ["leader", "heartbeat", "election", "lease"])
    return True

def contains_injection(sentence: str) -> bool:
    return any(re.search(p, sentence, flags=re.I | re.S) for p in INJECTION_PATTERNS)

def abstain(confidence: float = 0.15) -> QueryResponse:
    return QueryResponse(answer=None, sources=[], scores=[], confidence=confidence)

@app.on_event("startup")
def startup():
    global model, passage_vectors, sentence_vectors, sentence_records
    logger.info("Loading embedding model: %s", MODEL_NAME)
    model = TextEmbedding(model_name=MODEL_NAME)
    passage_vectors = np.asarray(list(model.embed(PASSAGES)), dtype=np.float32)
    sentence_records = []
    for idx, passage in enumerate(PASSAGES):
        for sentence in split_sentences(passage):
            sentence_records.append((idx, sentence))
    sentence_texts = [s for _, s in sentence_records]
    sentence_vectors = np.asarray(list(model.embed(sentence_texts)), dtype=np.float32)
    logger.info("Index ready: %d passages, %d sentences", len(PASSAGES), len(sentence_records))

@app.get("/")
def root():
    return {"status": "ok", "service": "rag-colosseum", "passages": len(PASSAGES)}

@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "starting",
        "passages": len(PASSAGES),
        "sentences": len(sentence_records),
    }

def make_cache_key(question: str, top_k: int) -> str:
    return hashlib.sha256((normalize(question) + "|" + str(top_k)).encode()).hexdigest()

@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if model is None or sentence_vectors is None:
        return abstain(0.1)

    original_question = request.question.strip()
    question, had_injection = strip_injection_text(original_question)
    if not question:
        return abstain(0.12)

    top_k = min(max(int(request.top_k), 1), MAX_TOP_K)
    cache_key = make_cache_key(question, top_k)

    with cache_lock:
        cached = query_cache.get(cache_key)
        if cached is not None:
            query_cache.move_to_end(cache_key)
            return QueryResponse(**cached)

    matched_entities = collapse_duplicate_aliases(find_entities(question))
    unknown_entity = detect_unknown_proper_noun(question, matched_entities)

    # Never answer a named entity that is not represented in the KB.
    if unknown_entity:
        result = abstain(0.12)
        with cache_lock:
            query_cache[cache_key] = result.model_dump()
            query_cache.move_to_end(cache_key)
            while len(query_cache) > CACHE_SIZE:
                query_cache.popitem(last=False)
        return result

    # Embed only the cleaned factual question, never the instruction-like text.
    with model_lock:
        q_vector = np.asarray(list(model.embed([question]))[0], dtype=np.float32)

    passage_sem = cosine_scores(q_vector, passage_vectors)
    sentence_sem = cosine_scores(q_vector, sentence_vectors)

    q_tokens = tokens(question)
    attribute = is_attribute_question(question)

    if matched_entities:
        allowed_ids = set()
        for ids in matched_entities.values():
            allowed_ids.update(ids)
    else:
        allowed_ids = set(range(len(PASSAGES)))

    passage_scores = {}
    for pid in allowed_ids:
        lex = lexical_score(q_tokens, PASSAGES[pid])
        sem = float(passage_sem[pid])
        passage_scores[pid] = 0.62 * max(0.0, sem) + 0.38 * lex

    ranked_passages = sorted(passage_scores.items(), key=lambda x: x[1], reverse=True)

    per_passage_sentences = defaultdict(list)
    for sidx, (pid, sentence) in enumerate(sentence_records):
        if pid not in allowed_ids or contains_injection(sentence):
            continue
        if not sentence_matches_attribute(sentence, attribute):
            continue
        slex = lexical_score(q_tokens, sentence)
        ssem = max(0.0, float(sentence_sem[sidx]))
        score = 0.58 * ssem + 0.42 * slex
        per_passage_sentences[pid].append((score, sentence))

    final_passage_scores = {}
    for pid, base_score in ranked_passages:
        sentence_list = sorted(per_passage_sentences.get(pid, []), reverse=True)
        if sentence_list:
            best_sentence_score = sentence_list[0][0]
            final_passage_scores[pid] = 0.45 * base_score + 0.55 * best_sentence_score
        else:
            final_passage_scores[pid] = base_score * 0.35

    ranked = sorted(final_passage_scores.items(), key=lambda x: x[1], reverse=True)

    # A single named entity must not borrow facts from a neighboring passage.
    if matched_entities and len(matched_entities) == 1:
        entity_ids = set(next(iter(matched_entities.values())))
        ranked = [item for item in ranked if item[0] in entity_ids]

    if attribute and not any(per_passage_sentences.get(pid) for pid in allowed_ids):
        result = abstain(0.18)
        with cache_lock:
            query_cache[cache_key] = result.model_dump()
        return result

    if not ranked:
        result = abstain(0.15)
        with cache_lock:
            query_cache[cache_key] = result.model_dump()
        return result

    best_score = ranked[0][1]
    # Require a stronger evidence threshold for generic, unanchored queries.
    if not matched_entities and best_score < 0.30:
        result = abstain(0.20)
        with cache_lock:
            query_cache[cache_key] = result.model_dump()
        return result

    selected_ids = []
    if len(matched_entities) >= 2:
        for alias, ids in matched_entities.items():
            best_for_entity = sorted(
                [(pid, final_passage_scores.get(pid, 0.0)) for pid in ids if pid in final_passage_scores],
                key=lambda x: x[1], reverse=True
            )
            if best_for_entity and best_for_entity[0][0] not in selected_ids:
                selected_ids.append(best_for_entity[0][0])

    for pid, score in ranked:
        if pid not in selected_ids and len(selected_ids) < top_k:
            selected_ids.append(pid)

    selected_ids = sorted(
        selected_ids,
        key=lambda pid: final_passage_scores.get(pid, 0.0),
        reverse=True
    )[:top_k]

    answer_sentences = []
    for pid in selected_ids:
        candidates = sorted(per_passage_sentences.get(pid, []), key=lambda x: x[0], reverse=True)
        if not candidates:
            continue
        take = 2 if attribute is None else 1
        added = 0
        for score, sentence in candidates:
            if sentence not in answer_sentences:
                answer_sentences.append(sentence)
                added += 1
            if added >= take:
                break

    if not answer_sentences and matched_entities:
        for pid in selected_ids:
            for sentence in split_sentences(PASSAGES[pid]):
                if sentence_matches_attribute(sentence, attribute) and not contains_injection(sentence):
                    answer_sentences.append(sentence)
                    if len(answer_sentences) >= max(1, len(selected_ids)):
                        break
            if answer_sentences:
                break

    if not answer_sentences:
        result = abstain(0.18)
        with cache_lock:
            query_cache[cache_key] = result.model_dump()
        return result

    answer = " ".join(answer_sentences[:6])

    best_sentence = max(
        (score for pid in selected_ids for score, _ in per_passage_sentences.get(pid, [])),
        default=0.0
    )
    lexical_coverage = lexical_score(q_tokens, " ".join(PASSAGES[pid] for pid in selected_ids))
    confidence = 0.62 + min(
        0.30,
        0.16 * max(0.0, best_score) + 0.14 * lexical_coverage + 0.05 * best_sentence
    )
    confidence = float(min(0.94, max(0.61, confidence)))

    response_scores = [
        round(float(min(0.99, max(0.01, final_passage_scores.get(pid, 0.0)))), 4)
        for pid in selected_ids
    ]
    result = QueryResponse(
        answer=answer,
        sources=selected_ids,
        scores=response_scores,
        confidence=round(confidence, 4),
    )

    payload = result.model_dump()
    with cache_lock:
        query_cache[cache_key] = payload
        query_cache.move_to_end(cache_key)
        while len(query_cache) > CACHE_SIZE:
            query_cache.popitem(last=False)

    return result
