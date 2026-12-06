# Theory for TZ‑2: semantic search, step by step

Read the steps in order. Each one builds on the previous one.
Every step ends with **"Check yourself"** questions. If you can answer them without looking back, you're ready to move on.

---

## Step 0. The big picture: what "search" actually is

**The problem:** you have a **corpus**, which is a collection of documents (here, 10,000 Wikipedia paragraphs). A user sends a **query** ("Which river is Baghdad on?"). The system has to return the **k** documents that are most likely to answer it, best first.

Every search method follows the same pattern:

```
score(query, document) → a number
sort all documents by score, descending → take top‑k
```

The methods differ only in how they compute `score`:

| Method | How it computes score | Idea |
|---|---|---|
| **BM25** (lexical) | counts shared **words**, weighted by how rare they are | "does the document contain the query's words?" |
| **Dense** (semantic) | **cosine similarity** between two meaning vectors | "does the document mean the same thing?" |
| **Hybrid** | merges the two ranked lists | "use the strengths of both" |

**Ground truth (qrels).** To measure quality you need to know the correct answers. `qrels` ("query relevance judgments") is a table of `(query_id, doc_id, relevance)` rows, written by people. Example: "question 17 → paragraph doc_1834 is relevant."

**Why this matters for RAG (next assignment):** RAG = search + an LLM writes the answer from the documents that were found. If search doesn't return the right paragraph in the top 5, the LLM never sees it and can't answer, however smart it is. That's why this task is about search alone.

**Check yourself**
1. Which three things does every search method need: input, output, and what in between?
2. What is a qrel, and who creates it?
3. Why can't a strong LLM in RAG make up for weak search?

---

## Step 1. Preparing text: tokens, normalization, Russian morphology

Before you count words, you have to decide **what counts as a word**.

1. **Tokenization:** split the text into pieces (tokens). The simplest way is to split on spaces and punctuation.
   `"Багдад расположен на реке Тигр."` → `["Багдад", "расположен", "на", "реке", "Тигр"]`
2. **Lowercasing:** `Багдад` → `багдад`, so that "Багдад" and "багдад" count as the same word.
3. **Removing punctuation:** `Тигр.` → `тигр`. If you skip this, "тигр." and "тигр" are different tokens and never match.

### Why Russian is harder than English
Russian words change their endings a lot (cases, numbers, genders):
`река, реки, реке, реку, рекой, реках`. That's 6 different tokens for one meaning.
The query says **"на какой реке"** but the document says **"по реке"** or **"река Тигр"**. Without normalization, BM25 sees **no match** for `реке` vs `река`.

Two ways to fix it:

| | **Stemming** (snowballstemmer) | **Lemmatization** (pymorphy3) |
|---|---|---|
| What it does | chops off the ending using rules | finds the dictionary form using a dictionary and morphological analysis |
| `реке` → | `рек` | `река` |
| `рекой` → | `рек` | `река` |
| Speed | very fast | slower |
| Quality | sometimes over-cuts or under-cuts (`лечу` from "fly" and from "heal" become the same) | more accurate, but ambiguous words still need a choice |

Both map different forms of a word to **one key**, so they match. The task asks you to compare BM25 **with and without** this step. The difference on Russian is usually large.

**Stop words** (и, в, на, какой) are very frequent and carry little meaning. BM25 already gives them a low weight through IDF (Step 2), so removing them is optional.

> Important: **embedding models (Step 3) do NOT need this preprocessing.** They have their own tokenizer and understand word forms. Stemming is only for BM25.

**Check yourself**
1. What happens to BM25 if you forget to strip punctuation?
2. What's the difference between a stem and a lemma? Give an example.
3. Why do you need stemming for BM25 but not for an embedding model?

---

## Step 2. Lexical search: TF, IDF, BM25

### 2.1 Intuition
A document is a good match for a query if:
- it contains the query's words, **many times** (TF, term frequency);
- those words are **rare** across the whole corpus (IDF, inverse document frequency). Matching on "Багдад" means a lot; matching on "на" means almost nothing;
- it is **not huge**. A long document contains many words just by chance, so it needs a penalty.

### 2.2 IDF
`N` = number of documents, `n(t)` = number of documents that contain word `t`.

```
IDF(t) = ln( (N − n(t) + 0.5) / (n(t) + 0.5) + 1 )
```

Example with N = 10,000:
- "багдад" appears in 12 documents → IDF ≈ ln(10000/12.5) ≈ **6.7** (strong signal)
- "на" appears in 8,000 documents → IDF ≈ ln(2000/8000 + 1) ≈ **0.22** (almost nothing)

### 2.3 The BM25 formula
For query Q and document D:

```
score(D, Q) = Σ over words q in Q:
              IDF(q) · f(q,D) · (k1 + 1)
              ─────────────────────────────────────────
              f(q,D) + k1 · (1 − b + b · |D| / avgdl)
```

- `f(q,D)` = how many times word q appears in D
- `|D|` = length of D in words, `avgdl` = average document length in the corpus
- **k1** (usually 1.2–2.0) controls **saturation**: the 1st occurrence of a word adds a lot, the 10th adds very little. Plain TF would grow forever, so 10 occurrences of "Багдад" would beat a relevant paragraph unfairly.
- **b** (usually 0.75) controls **length normalization**: 0 means ignore length, 1 means normalize fully.

**Important property: a BM25 score has no upper bound.** It can be 3.2 or 27.5 depending on the query. You can't compare it directly with cosine similarity (0..1). This matters for Hybrid (Step 6) and for the threshold (Step 9).

### 2.4 Inverted index
To avoid scanning all documents for every query, BM25 libraries build an **inverted index**: `word → list of documents that contain it`. A query only touches documents that share at least one word with it, which is very fast.

### 2.5 Strengths and weaknesses
- ✅ Exact names, dates, numbers, rare terms ("ГОСТ 7.32‑2017", "Хрущёв", "1961").
- ✅ No model, no GPU, easy to explain.
- ❌ **Vocabulary mismatch:** the query "автомобиль" and a document that says "машина" share no words, so the score is 0.
- ❌ Doesn't understand paraphrases or word order ("собака укусила человека" = "человек укусил собаку").

**Check yourself**
1. Why does the word "на" contribute almost nothing to the score?
2. What would go wrong if TF grew linearly with no saturation (k1)?
3. Why can't you directly compare a BM25 score of 14.3 with a cosine score of 0.82?
4. Give a query where BM25 returns 0 relevant results although a relevant paragraph exists.

---

## Step 3. Embeddings: text → a vector of meaning

### 3.1 What it is
An **embedding** is a list of numbers (a vector), for example 384 or 1024 numbers, that represents the **meaning** of a text. Texts with similar meanings get vectors that point in **similar directions**.

```
"На какой реке стоит Багдад?"      → [0.12, −0.03, 0.48, …]   (384 numbers)
"Багдад расположен на реке Тигр"   → [0.10, −0.01, 0.51, …]   ← close
"Рецепт борща со свёклой"          → [−0.40, 0.22, 0.02, …]   ← far away
```

### 3.2 Where it comes from
1. A **subword tokenizer** splits text into pieces: `Багдад` → `▁Баг`, `дад`. The model knows every piece, so any word works, including typos.
2. A **transformer encoder** (a BERT-like network) turns each token into a vector that takes the context into account.
3. **Pooling** combines the token vectors into one vector for the whole text (usually the mean, "mean pooling").
4. The model was **trained contrastively** on millions of pairs (question, relevant passage): pull the pair's vectors together, push them away from other texts in the batch. **That's why closeness of vectors = closeness of meaning.** The model learned it from data.

This setup is called a **bi-encoder**: the query and the document are encoded **separately**. That's the key to speed. All documents are encoded **once ahead of time**, and each request only needs the query encoded (one forward pass).

### 3.3 Things to know about specific models
- **`intfloat/multilingual-e5-small`**: 384 dimensions, fast on CPU. It was **trained with prefixes**: queries as `"query: ..."`, documents as `"passage: ..."`. Without the prefixes, quality drops noticeably. The prefix tells the model which role the text plays (an asymmetric task: a short question vs a long passage).
- **`BAAI/bge-m3`**: 1024 dimensions, larger and more accurate, slower on CPU, no prefixes needed.
- **Max length:** models have a token limit (e5: 512). A longer text is **truncated** and the end is lost. Wikipedia paragraphs usually fit.
- **Multilingual** means Russian, English and Kazakh share one vector space. The Russian query "собака" ends up close to the English text "dog".

### 3.4 Strengths and weaknesses
- ✅ Paraphrases and synonyms ("автомобиль" ≈ "машина"), typos, other languages.
- ❌ Weaker on exact rare identifiers, numbers and names the model rarely saw in training.
- ❌ Needs model inference; it's a black box.

**Check yourself**
1. What does one number in the vector mean? (Trick question: think about it.)
2. Why do you compute document embeddings once and the query embedding on every request?
3. What happens if you forget the `query:` / `passage:` prefixes for e5?
4. Why does a vector model handle the "автомобиль / машина" case and BM25 doesn't?

---

## Step 4. Comparing vectors: dot product, cosine, search in numpy

### 4.1 Dot product and cosine
For vectors a and b:
```
dot(a, b)    = a1·b1 + a2·b2 + … + an·bn
|a|          = sqrt(a1² + a2² + … + an²)        (length, "norm")
cosine(a, b) = dot(a, b) / (|a| · |b|)          (cosine of the angle between them)
```
Cosine ranges from −1 to 1: 1 means the same direction, 0 means unrelated (perpendicular), −1 means opposite. **It depends only on direction, not on length.**

**Worked example:** a = (1, 2, 2), b = (2, 1, 2)
- dot = 1·2 + 2·1 + 2·2 = 8
- |a| = sqrt(1+4+4) = 3, |b| = 3
- cosine = 8 / 9 ≈ **0.89**

### 4.2 The normalization trick
If you **normalize** every vector ahead of time (divide it by its length so that |v| = 1), then
```
cosine(a, b) = dot(a, b)
```
The division disappears, so search becomes a plain matrix multiplication.

### 4.3 Search in numpy
```
E  = corpus embeddings, shape (10000, 384), each row normalized   → saved in .npy
q  = query embedding, shape (384,), normalized
scores = E @ q           → shape (10000,): the cosine with each document
top_k  = argsort(−scores)[:k]
```
That's all "vector search" is. Cost: 10,000 × 384 multiplications ≈ 4M operations, **under a millisecond**.
Memory: 10,000 × 384 × 4 bytes (float32) ≈ **15 MB**.
(Optimization: `np.argpartition` finds the top‑k without sorting all 10,000. Optional.)

### 4.4 Scores from e5 are "squeezed"
A known e5 quirk: cosine scores usually fall in a narrow range (around 0.7–0.9) even for unrelated texts. That's a side effect of how it was trained. **The ranking is still correct**, but the raw numbers look unusual. Remember this for the threshold (Step 9).

**Check yourself**
1. Compute the cosine of (3, 4) and (4, 3).
2. Why does normalizing ahead of time turn cosine into a dot product?
3. What shape does `E @ q` have, and what does each element mean?
4. How much memory do 10,000 vectors of 1024 float32 numbers take?

---

## Step 5. Vector databases: Qdrant / pgvector

### 5.1 Why do they exist, if numpy takes 1 ms?
For 10,000 documents they aren't needed. They matter at **millions** of documents and in production:
- **Scale:** brute force over 100M vectors is too slow, so they use **approximate search (ANN)**;
- **Persistence and updates:** add or delete documents without rebuilding the whole matrix;
- **Filtering:** "nearest neighbours, but only where `lang = ru` and `date > 2020`";
- **A server with an API** that several services can use.

The task asks for this so you learn the tool and **check it against your hand-written numpy version.**

### 5.2 ANN and HNSW (intuition)
**HNSW** (Hierarchical Navigable Small World) builds a **graph**: each vector is connected to its close neighbours, and there are several "levels" (like highways over local roads). A search starts at the top level, greedily moves toward the query, then goes down a level. It visits a few hundred nodes instead of millions.
- It's **approximate**: it can sometimes miss the true nearest neighbour.
- Parameters: `M` (connections per node), `ef` (how wide the search is). More means more accurate and slower.

### 5.3 Why "results must match numpy"
numpy brute force is the **exact answer**. If the database returns a different top‑k, one of these is wrong:
- different vectors were loaded (for example, without the `passage:` prefix, or not normalized);
- the database uses a different distance (Euclid or Dot instead of Cosine);
- ANN made an approximation error. To check, use **exact search** (`exact=True` in Qdrant). With 10k documents it's fast anyway.

### 5.4 Basic Qdrant terms
- **Collection** = a table of vectors with a fixed dimension and distance (`Cosine`).
- **Point** = `id` + `vector` + `payload` (any JSON: title, text).
- **Search** = vector + `limit` → list of `(id, score, payload)`.

pgvector does the same thing inside PostgreSQL: a `vector(384)` column, the `<=>` operator (cosine distance = 1 − cosine), and an HNSW/IVFFlat index.

**Check yourself**
1. Why isn't a vector database needed for 10k documents, and why might it be needed for 100M?
2. What does "approximate" mean in ANN, and how is it different from numpy search?
3. Name 3 reasons the database's top‑5 might differ from numpy's.

---

## Step 6. Hybrid search: Reciprocal Rank Fusion (RRF)

### 6.1 Why combine
BM25 is strong on names, dates and rare words; dense is strong on paraphrases. Their mistakes are **different**, so combining them can fix both.

### 6.2 Why not just add the scores
BM25 = 14.3 (no bound), cosine = 0.82 (squeezed into 0.7–0.9). If you add them, **BM25 dominates completely**. You'd have to normalize them, and normalizing is fragile.

### 6.3 RRF: use the **rank** instead of the score
```
RRF(d) = Σ over each list:  1 / (60 + rank of d in that list)
```
Ranks start at 1. If a document isn't in a list, that list contributes **0** for it. The constant 60 smooths things out: the difference between rank 1 and rank 2 isn't huge, and documents further down the list still count.

**Worked example** (top‑3 from each method):
- BM25: [D3, D1, D7]
- Dense: [D1, D5, D3]

| Doc | from BM25 | from Dense | RRF |
|---|---|---|---|
| D1 | 1/(60+2) = 0.01613 | 1/(60+1) = 0.01639 | **0.03252** |
| D3 | 1/61 = 0.01639 | 1/63 = 0.01587 | **0.03226** |
| D5 | 0 | 1/62 = 0.01613 | 0.01613 |
| D7 | 1/63 = 0.01587 | 0 | 0.01587 |

Result: **D1, D3, D5, D7**. Documents that both methods found near the top win.

**Notes:**
- The highest possible RRF score is 2/61 ≈ **0.0328** (rank 1 in both lists). So the `"score": 0.82` in the brief's hybrid example **can't be an RRF score**. Something to discuss.
- You usually take more candidates from each list than the final k (for example top‑100), so the fusion has enough to work with.
- RRF **doesn't always win**. If one method is much worse, it can pull the result down. That's fine if you measure it honestly.

**Check yourself**
1. Compute RRF for: BM25 [A, B, C], Dense [C, A, D].
2. Why is RRF more convenient than "BM25_score + cosine"?
3. What is the maximum RRF score with two lists and k=60?

---

## Step 7. Measuring quality: recall@k, MRR, nDCG

### 7.1 For each query → then average over queries
Every metric is computed **for one query** and then **averaged** over all queries (300 in Part A).

### 7.2 recall@k (as the brief defines it)
> The share of queries where **at least one** relevant document is in the top‑k.

For one query: 1 if a relevant document is in the top‑k, otherwise 0. Then take the mean.
(Strictly speaking this is **hit rate / success@k**. "Classic" recall@k = *the share of all relevant documents found in the top‑k*: if 2 are relevant and 1 was found, that's 0.5. We use the brief's definition and mention it in the README.)

### 7.3 MRR@10 (Mean Reciprocal Rank)
For a query: `1 / position of the first relevant document`, or **0** if it isn't in the top‑10. Then average.
It rewards **putting the right answer at the top**: position 1 → 1.0, position 2 → 0.5, position 3 → 0.33.

### 7.4 Worked example (3 queries)
The first relevant document is at position: q1 → **1**, q2 → **3**, q3 → **15**.

| Metric | q1 | q2 | q3 | Mean |
|---|---|---|---|---|
| recall@1 | 1 | 0 | 0 | **0.333** |
| recall@5 | 1 | 1 | 0 | **0.667** |
| recall@20 | 1 | 1 | 1 | **1.000** |
| MRR@10 | 1 | 1/3 | 0 (15 > 10) | **0.444** |

This is exactly the kind of "small hand-made example" the brief requires you to write tests for (worth 15 points).

### 7.5 nDCG@10 (used in the reference numbers)
It accounts for **all** relevant documents and their **positions**, with a logarithmic discount: a hit at position 1 is worth 1, at position 2 it's 1/log2(3) ≈ 0.63, and so on. Then it's normalized against the ideal ranking (0..1). The brief doesn't ask for it, but it's needed for a **fair comparison** with NanoRuMTEB (BM25 0.70 / dense 0.87).

### 7.6 Why recall@5 matters most for RAG
In RAG you usually pass the **top‑5** to the LLM. If the right paragraph is among those 5, the LLM can find the answer, even if it isn't first. If it isn't in the top‑5, there's no answer.

### 7.7 Fair comparison (the 25-point criterion)
- **Same queries and same corpus** for every method. Otherwise the work is sent back.
- **A fixed seed** for the subsample, so a rerun gives the same numbers.
- Time: **ms per query** (averaged, after a warm-up run) and **indexing time** for the corpus, measured separately.

**Check yourself**
1. 4 queries, first relevant document at positions: 2, 1, none, 7. Compute recall@1, recall@5 and MRR@10.
2. How is the brief's "recall@k" different from classic recall@k?
3. Why would comparing BM25 on one subsample and dense on another be meaningless?

---

## Step 8. Building the corpus subsample (why "noise" is needed)

The full corpus has 56,826 paragraphs, which is slow to embed on a CPU. So:
1. Take **300 questions** at random with **seed=42**, so it's reproducible.
2. Add **all their relevant paragraphs** from qrels. Otherwise some questions would have no correct answer in the corpus, and the metrics would drop for reasons unrelated to search quality.
3. Fill up to 10,000 with **random "noise" paragraphs**, called distractors.

**Why the noise:** without it the corpus would have about 500 paragraphs, all of them relevant to something. Search would be too easy and the numbers too optimistic. Noise makes it closer to a real knowledge base.
Note: random noise is usually **"easy"** (unrelated topics). "Hard" negatives (similar topic, but not the answer) are tougher. Worth mentioning in the conclusions.

**Reproducibility:** `prepare.py` run twice gives identical files: fixed seed, fixed order, no dependence on sets/dicts with random ordering.

**Check yourself**
1. What happens to the metrics if you forget to add the relevant paragraphs to the corpus?
2. Why add noise at all, and why does random noise make the task easier than real life?

---

## Step 9. The "nothing found" threshold

### 9.1 The problem
Search **always** returns a top‑k, even when the answer isn't in the corpus at all. The service has to be able to say "nothing found" (`found: false`) instead of confidently returning something irrelevant. In RAG this is what prevents made-up answers.

### 9.2 How to choose the threshold from data
1. Two groups of queries:
   - **50 answerable**: their answer is in the corpus;
   - **50 unanswerable**: their relevant paragraphs are **guaranteed absent** from the corpus.
2. For each query, record the **score of the best result** (top‑1).
3. Plot **two histograms** on one chart. Answerable queries usually score higher, unanswerable ones lower, but the two **overlap**.
4. For a candidate threshold t:
   - **True refusals** = the share of unanswerable queries with top‑1 < t (good, we correctly said "no");
   - **False refusals** = the share of answerable queries with top‑1 < t (bad, the answer was there and we said "no").
5. Choose t as a trade-off. Options: maximize (true refusals − false refusals), or "at most 5% false refusals".

This is the classic **precision / recall-style trade-off**: raise the threshold and you refuse more often, both correctly and incorrectly.

### 9.3 Pitfalls
- **The threshold depends on the score scale**, so each mode needs its own: BM25 (no bound), cosine (squeezed 0.7–0.9 for e5), RRF (0..0.033). Possible options: a separate threshold per mode, or use the dense score for the "found or not" decision in hybrid mode.
- Unanswerable questions **must not change the main corpus**, or the table isn't computed on the same corpus anymore (the rule from Step 7.7).
- For BM25 the top‑1 score also depends on query length (more words means more terms in the sum), so a single threshold is less reliable.

**Check yourself**
1. What are a "true refusal" and a "false refusal"? Which one is worse for RAG, and why?
2. If the histograms overlap completely, what does that tell you?
3. Why can't one threshold serve bm25, dense and hybrid?

---

## Step 10. Part B: kNN classification by nearest neighbours

### 10.1 The idea
There are labelled phrases (`train`: phrase → intent). For a new phrase:
1. Find the **k nearest** phrases in train (the same dense search: cosine).
2. Its intent = the **most common** intent among those k neighbours (a majority vote).

Example, k=5. Query: "поставь будильник на семь". Neighbours: alarm_set, alarm_set, alarm_set, alarm_query, calendar_set → **alarm_set**.

### 10.2 Choosing k
- **k=1**: copies the single nearest neighbour, which is sensitive to noise and labelling mistakes.
- **k too large**: the vote drifts toward frequent intents and distant phrases.
- Try k = 1, 3, 5, 10, 20… and pick the one with the best accuracy **on the validation split**, then report the final number on **test**. If you pick k on test, you're quietly fitting to test, and the number will be too optimistic.
- **Ties** (2 vs 2): need a rule. For example, the intent with the higher summed similarity, or the nearest neighbour decides.
- Variation: a **weighted** vote (closer neighbours get a bigger vote).

### 10.3 Metric
**accuracy** = the share of test queries where the predicted intent is correct.

### 10.4 kNN vs an LLM classifier (task 1), for the README
| | kNN on embeddings | LLM classifier |
|---|---|---|
| Needs labelled data | yes, a lot (train) | no / a few examples in the prompt |
| Speed | milliseconds | hundreds of ms to seconds |
| Cost | almost free (local model) | pay per token |
| New intent | add examples, no retraining | edit the prompt |
| Explainability | "here are the 5 similar examples" | the model's reasoning |
| Accuracy | high with good data | high zero-shot, depends on the prompt |

**Check yourself**
1. Why choose k on validation and not on test?
2. What happens to kNN with k = the size of the whole train set?
3. When would you pick an LLM instead of kNN for classification?

---

## Step 11. Error slices: where each method wins

Averages hide the details. For each query, compare the methods (for example by reciprocal rank):
- **BM25 better than dense**: usually **names, dates, numbers, rare terms**, and exact wording ("В каком году родился Циолковский?"). Dense "smears" exact tokens.
- **Dense better than BM25**: **paraphrases and synonyms**, where the question and the answer use different words ("Кто написал «Войну и мир»?" → a paragraph saying "роман Льва Толстого…").

You need **5 examples from each side** with an explanation of **what they have in common**. This is worth 15 points together with the conclusion "which approach would you use in RAG, and why".

**Check yourself**
1. Come up with one query where BM25 should win, and one where dense should.

---

## Step 12. Service engineering (FastAPI)

- **Load the model and indexes once at startup**, not on every request. Otherwise you won't fit in 1 second.
- Per request: embed the query (~10–50 ms on CPU for a small model) → search (~1 ms) → build the response.
- **422 validation** via Pydantic / FastAPI parameters: `q` with minimum length 1, `k` with `ge=1, le=50`. FastAPI returns 422 on its own when these are violated. (Decide: does a query made only of spaces count as empty?)
- `took_ms` = time from receiving the request to building the response.
- `snippet` = the first ~200 characters of the paragraph.

---

## Step 13. Bonus concepts (short)

- **Reranker (cross-encoder):** unlike a bi-encoder, it takes the **query and the document together** and outputs one relevance number. Much more accurate, but much slower (one forward pass per pair), so it only re-sorts the **top‑20** from the first stage. "Retrieve fast, rerank precisely."
- **Vector quantization:** float32 = 4 bytes per number. **int8** = 1 byte (4× less memory, small recall loss). **binary** = 1 bit (32× less), compared with Hamming distance, usually with rescoring of the top results at full precision.
- **UMAP:** reduces 384-dimensional vectors to 2D for a plot. If embeddings are good, phrases from the same domain form clusters.
- **Typos, transliteration, Kazakh:** BM25 breaks on typos (`Багдат` ≠ `Багдад`); dense with subword tokens and multilingual training usually holds up better.

---

## Glossary

| Term | Short meaning |
|---|---|
| Corpus | the collection of documents we search in |
| Query | the user's request |
| qrels | human-written relevance judgments (query → relevant documents) |
| Token | a piece of text after splitting (a word or a subword) |
| Stemming / lemmatization | reducing word forms to one key: a stem / a dictionary form |
| TF / IDF | how often a word appears in a document / how rare it is in the corpus |
| BM25 | a lexical relevance formula with TF saturation and length normalization |
| Inverted index | word → list of documents that contain it |
| Embedding | a vector of numbers representing the meaning of a text |
| Bi-encoder | query and document are encoded separately (fast) |
| Cross-encoder | query and document are encoded together (accurate, slow) |
| Cosine similarity | the cosine of the angle between vectors; for normalized vectors = dot product |
| ANN / HNSW | approximate nearest-neighbour search / a graph-based algorithm for it |
| RRF | merging rankings by the sum of 1/(60 + rank) |
| recall@k (in the brief) | the share of queries with a relevant document in the top‑k |
| MRR@10 | the mean of 1/(position of the first relevant document), 0 if not in the top‑10 |
| nDCG@10 | a rank quality metric with a log discount, normalized to the ideal ranking |
| Threshold | the minimum top‑1 score below which we answer "nothing found" |
| kNN | classification by a vote of the k nearest neighbours |
| Seed | the starting value of a random generator, for reproducibility |
