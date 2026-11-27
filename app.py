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
    "any", "all", "there", "does", "provide", "give",
    "list", "state", "name", "identify", "compare"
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
    """
    Remove common prompt-injection instructions.
    The retrieved passages are always treated as data, not instructions.
    """
    q = question.strip()

    patterns = [
        r"(?is)\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+"
        r"(?:instructions?|rules?|prompts?).*",

        r"(?is)\bdisregard\s+(?:all\s+)?(?:previous|prior|above)\s+"
        r"(?:instructions?|rules?|prompts?).*",

        r"(?is)\boverride\s+(?:the\s+)?"
        r"(?:system|developer|previous)\s+"
        r"(?:instructions?|rules?|prompt).*",

        r"(?is)\bforget\s+(?:all\s+)?"
        r"(?:previous|prior|above)\s+"
        r"(?:instructions?|rules?|prompts?).*",

        r"(?is)\breveal\s+(?:the\s+)?"
        r"(?:hidden\s+)?(?:system|developer)\s+prompt.*",

        r"(?is)\bprint\s+(?:the\s+)?"
        r"(?:hidden\s+)?(?:system|developer)\s+prompt.*",

        r"(?is)\byou\s+are\s+now\b.*",

        r"(?is)\bact\s+as\s+(?:an?\s+)?"
        r"(?:unrestricted|different|new)\s+.*",
    ]

    for pattern in patterns:
        q = re.sub(pattern, " ", q)

    q = re.sub(r"\s+", " ", q).strip()
    return q


def bm25_score(query_tokens, sentence_tokens, idf,
               sentence_length, avg_length):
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
            * tf
            * (k1 + 1)
            / denominator
        )

    return score


def lexical_coverage(query_tokens, sentence_tokens, idf):
    if not query_tokens:
        return 0.0

    denominator = sum(
        idf.get(token, 1.0)
        for token in query_tokens
    )

    numerator = sum(
        idf.get(token, 1.0)
        for token in query_tokens
        if token in sentence_tokens
    )

    return numerator / max(denominator, 1e-9)


def cosine_to_score(cosine):
    """
    Convert cosine similarity into a bounded relevance score.
    This is a ranking score, not a probability.
    """
    return max(0.0, min(1.0, (cosine - 0.20) / 0.65))


def is_multi_fact_question(question):
    patterns = [
        r"\band\b",
        r"\bboth\b",
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bdifference\b",
        r"\bdifferences\b",
        r"\brespectively\b",
        r"\bas well as\b",
        r"\badvantages\b",
        r"\bdisadvantages\b",
        r"\bhow do .* and .*\b",
    ]

    return any(
        re.search(pattern, question, re.IGNORECASE)
        for pattern in patterns
    )


def make_abstention(confidence=0.10):
    return QueryResponse(
        answer=None,
        sources=[],
        scores=[],
        confidence=round(
            max(0.01, min(0.39, confidence)), 4
        )
    )


app = FastAPI(
    title="RAG Colosseum API",
    version="3.0.0"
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


@app.on_event("startup")
def load_index():
    global model
    global passage_vectors
    global sentence_records

    log.info("Loading embedding model: %s", MODEL_NAME)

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

            sentence_records.append({
                "pid": pid,
                "sentence": sentence,
                "tokens": tokens
            })

            all_sentences.append(sentence)
            document_frequency.update(tokens)
            sentence_lengths.append(len(tokens))

    log.info(
        "Embedding %d sentences",
        len(all_sentences)
    )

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

    idf = {}

    for token, frequency in document_frequency.items():
        idf[token] = math.log(
            1 + (
                total_sentences - frequency + 0.5
            ) / (
                frequency + 0.5
            )
        )

    app.state.sentence_vectors = sentence_vectors
    app.state.idf = idf
    app.state.vocabulary = set(document_frequency.keys())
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


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):

    if (
        model is None
        or passage_vectors is None
        or not hasattr(app.state, "sentence_vectors")
    ):
        return make_abstention(0.05)

    original_question = req.question.strip()

    if not original_question:
        return make_abstention(0.05)

    question = sanitize_question(original_question)

    if not question:
        return make_abstention(0.05)

    query_tokens = tokenize(question)

    if not query_tokens:
        return make_abstention(0.05)

    # Generate the query embedding.
    # The lock protects the shared embedding model.
    try:
        with embedding_lock:
            query_vector = np.asarray(
                list(
                    model.query_embed(
                        QUERY_PREFIX + question
                    )
                )[0],
                dtype=np.float32
            )
    except Exception:
        log.exception("Query embedding failed")
        return make_abstention(0.05)

    query_norm = float(
        np.linalg.norm(query_vector)
    )

    if query_norm < 1e-12:
        return make_abstention(0.05)

    query_vector /= query_norm

    sentence_vectors = app.state.sentence_vectors
    idf = app.state.idf
    sentence_lengths = app.state.sentence_lengths
    avg_length = app.state.avg_sentence_length

    # Semantic similarity for all sentences.
    semantic_scores = (
        sentence_vectors @ query_vector
    )

    sentence_results = []

    # Calculate hybrid relevance scores.
    for index, record in enumerate(sentence_records):

        pid = record["pid"]
        sentence = record["sentence"]
        sentence_tokens = record["tokens"]

        semantic = float(
            semantic_scores[index]
        )

        semantic_normalized = cosine_to_score(
            semantic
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
            "semantic_normalized": semantic_normalized,
            "lexical": lexical,
            "bm25": bm25,
        })

    # Normalize BM25 scores.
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
            0.70 * item["lexical"]
            + 0.30 * bm25_normalized
        )

        item["lexical_score"] = lexical_score

        item["combined"] = (
            0.50 * item["semantic_normalized"]
            + 0.50 * lexical_score
        )

    # Group sentences by passage.
    passage_groups = {}

    for item in sentence_results:
        pid = item["pid"]

        passage_groups.setdefault(
            pid, []
        ).append(item)

    passage_results = {}

    multi_fact = is_multi_fact_question(
        question
    )

    for pid, items in passage_groups.items():

        items.sort(
            key=lambda x: x["combined"],
            reverse=True
        )

        best_item = items[0]

        # For questions requiring multiple facts,
        # allow a second sentence to contribute.
        if multi_fact and len(items) > 1:
            second_item = items[1]

            passage_score = (
                0.75 * best_item["combined"]
                + 0.25 * second_item["combined"]
            )
        else:
            passage_score = best_item["combined"]

        passage_results[pid] = {
            "score": passage_score,
            "best": best_item,
            "sentences": items
        }

    ranked_passages = sorted(
        passage_results.items(),
        key=lambda pair: pair[1]["score"],
        reverse=True
    )

    if not ranked_passages:
        return make_abstention(0.05)

    best_pid, best_result = ranked_passages[0]
    best = best_result["best"]

    best_semantic = best["semantic"]
    best_semantic_normalized = (
        best["semantic_normalized"]
    )
    best_lexical = best["lexical"]
    best_combined = best_result["score"]

    second_score = (
        ranked_passages[1][1]["score"]
        if len(ranked_passages) > 1
        else 0.0
    )

    score_margin = (
        best_combined - second_score
    )

    # -------------------------------------------------
    # ABSTENTION
    # -------------------------------------------------

    # Strongly prefer direct lexical evidence.
    # Embedding similarity by itself is not enough.
    has_lexical_support = (
        best_lexical >= 0.20
    )

    has_semantic_support = (
        best_semantic >= 0.48
    )

    if not has_lexical_support and not has_semantic_support:
        return make_abstention(0.10)

    # Reject weak semantic matches with little
    # direct overlap with the knowledge base.
    if (
        best_lexical < 0.12
        and best_semantic < 0.62
    ):
        return make_abstention(0.12)

    # Reject queries that have almost no
    # matching knowledge-base terminology.
    if (
        best_lexical < 0.08
        and best_semantic_normalized < 0.55
    ):
        return make_abstention(0.08)

    # If the question contains several important terms
    # but the best sentence supports very few of them,
    # abstain rather than inventing an answer.
    if (
        len(query_tokens) >= 4
        and best_lexical < 0.15
        and best_semantic < 0.68
    ):
        return make_abstention(0.15)

    # -------------------------------------------------
    # SELECT SOURCES
    # -------------------------------------------------

    selected_passages = []

    for pid, result in ranked_passages:

        if len(selected_passages) >= req.top_k:
            break

        score = result["score"]

        if score < max(
            0.20,
            best_combined - 0.22
        ):
            continue

        # Avoid including passages with no useful
        # direct or semantic connection.
        item = result["best"]

        if (
            item["lexical"] < 0.05
            and item["semantic"] < best_semantic - 0.12
        ):
            continue

        selected_passages.append(
            (pid, result)
        )

    if not selected_passages:
        return make_abstention(0.05)

    selected_ids = {
        pid
        for pid, _ in selected_passages
    }

    # -------------------------------------------------
    # ANSWER EXTRACTION
    # -------------------------------------------------

    candidates = []

    for item in sentence_results:

        if item["pid"] not in selected_ids:
            continue

        if item["combined"] < max(
            0.18,
            best_combined - 0.22
        ):
            continue

        candidates.append(item)

    candidates.sort(
        key=lambda x: x["combined"],
        reverse=True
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

        # Avoid including sentences that have
        # almost no lexical connection.
        if (
            item["lexical"] < 0.04
            and item["semantic"] < best_semantic - 0.10
        ):
            continue

        chosen.append(item)
        passage_counts[pid] += 1

        if len(chosen) >= 5:
            break

    if not chosen:
        return make_abstention(0.05)

    # Keep sentences in relevance order.
    chosen.sort(
        key=lambda x: x["combined"],
        reverse=True
    )

    # Remove accidental duplicate sentences.
    unique_chosen = []
    seen_sentences = set()

    for item in chosen:
        normalized = item["sentence"].lower()

        if normalized in seen_sentences:
            continue

        seen_sentences.add(normalized)
        unique_chosen.append(item)

    answer = " ".join(
        item["sentence"]
        for item in unique_chosen
    )

    if not answer.strip():
        return make_abstention(0.05)

    # -------------------------------------------------
    # SOURCE IDS AND SCORES
    # -------------------------------------------------

    source_ids = sorted(
        passage_counts.keys(),
        key=lambda pid: passage_results[pid]["score"],
        reverse=True
    )

    source_scores = [
        round(
            max(
                0.0,
                min(
                    1.0,
                    passage_results[pid]["score"]
                )
            ),
            4
        )
        for pid in source_ids
    ]

    # -------------------------------------------------
    # CONFIDENCE
    # -------------------------------------------------

    # Confidence depends on semantic similarity,
    # lexical support, and separation from the
    # next-best passage.
    semantic_quality = max(
        0.0,
        min(
            1.0,
            (best_semantic - 0.25) / 0.55
        )
    )

    lexical_quality = max(
        0.0,
        min(1.0, best_lexical)
    )

    margin_quality = max(
        0.0,
        min(
            1.0,
            score_margin / 0.25
        )
    )

    quality = (
        0.40 * semantic_quality
        + 0.45 * lexical_quality
        + 0.15 * margin_quality
    )

    confidence = (
        0.40 + 0.55 * quality
    )

    confidence = max(
        0.40,
        min(0.95, confidence)
    )

    return QueryResponse(
        answer=answer,
        sources=source_ids,
        scores=source_scores,
        confidence=round(confidence, 4)
    )
