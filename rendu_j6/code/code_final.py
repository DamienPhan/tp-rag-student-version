# %% [markdown 1] # Mini-projet RAG agentique · J5 Promptfoo · J6 Optimisation

# %% [markdown 2] # Partie 1 · Mini-projet : une équipe d'agents de veille scientifique

# %% [markdown 3] # Mini-projet : une équipe d'agents de veille scientifique

# %% [markdown 4] ## 0. Installation et données

# %% [cellule 6]
%pip install -q -U transformers accelerate sentence-transformers chromadb rank_bm25 pypdf langgraph

# %% [cellule 8]
import difflib
import hashlib
import json
import os
import shutil
import sys
import html
import operator
import re
import time
import uuid
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal, TypedDict

import chromadb
import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

IN_COLAB = "google.colab" in sys.modules or Path("/content").exists() and "COLAB_RELEASE_TAG" in os.environ
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    DTYPE = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
else:
    DTYPE = torch.float32
    print("⚠️ Pas de GPU : le notebook tourne sur CPU, mais une exécution de l'équipe prendra des dizaines de minutes.")
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9 if DEVICE == "cuda" else 0.0
# Below ~12 GB (e.g. an 8 GB RTX 3060 Ti) the LLM is loaded in 4-bit: results are NOT comparable with the fp16 Colab runs,
# so they are stored in separate files (see 0.2).
LOAD_4BIT = DEVICE == "cuda" and VRAM_GB < 12
MODEL_VARIANT = "4bit" if LOAD_4BIT else ("fp16" if DEVICE == "cuda" else "cpu")
print(f"Environnement : {'Colab' if IN_COLAB else 'local'} | appareil : {DEVICE} ({VRAM_GB:.0f} Go) | dtype : {DTYPE} | variante : {MODEL_VARIANT}")
pd.set_option("display.max_colwidth", 300)
set_seed(42)

# %% [markdown 9] ### 0.2 Stockage persistant

# %% [cellule 11]
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_DIR = Path("/content/drive/MyDrive/mini-projet")   # project folder on Drive (can be shared, or a shortcut to a shared folder)
    DRIVE_DIR.mkdir(exist_ok=True)
else:
    DRIVE_DIR = Path(os.environ.get("MINI_PROJET_DIR", "persist")).resolve()  # local run: everything is kept in ./persist

CACHE_DIR = DRIVE_DIR / "j6_cache"                                  # computed once, reused: embeddings, extracted pages
OUT_DIR = DRIVE_DIR / "mini_projet_outputs"                         # files to hand in: traces, tables, results.json
RESULTS_PATH = DRIVE_DIR / "resultats_mini_projet.jsonl"            # part 1: one line per (system, question)
VARIANT_SUFFIX = "" if MODEL_VARIANT == "fp16" else f"_{MODEL_VARIANT}"   # never mix runs of different model variants
BASELINE_PATH = DRIVE_DIR / f"j6_baseline{VARIANT_SUFFIX}.jsonl"           # step 00: greedy baseline, one line per (seed, question)
SAMPLED_PATH = DRIVE_DIR / f"j6_baseline_sampled{VARIANT_SUFFIX}.jsonl"    # step 00: sampled baseline
for folder in (CACHE_DIR, OUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def cached_json(name, key, compute):
    """Returns the cached value when its key matches, otherwise computes it and stores it on Drive."""
    path = CACHE_DIR / f"{name}.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("key") == key:
            return stored["value"]
    value = compute()
    path.write_text(json.dumps({"key": key, "value": value}, ensure_ascii=False), encoding="utf-8")
    return value


def save_output(name, text):
    """Writes a deliverable both locally and on Drive."""
    for folder in (Path("."), OUT_DIR):
        (folder / name).write_text(text, encoding="utf-8")
    return OUT_DIR / name


print("Stockage persistant :", DRIVE_DIR, "| cache :", CACHE_DIR.name, "| sorties :", OUT_DIR.name)

# %% [markdown 12] ### 0.3 Corpus

# %% [cellule 14]
DATA = Path("data")
if not (DATA / "patents").exists():  # sur Colab ou Kaggle
    !git clone -q --depth 1 --filter=blob:none --sparse https://github.com/vincentmartin/tp-rag-student-version.git
    !git -C tp-rag-student-version sparse-checkout set data/arxiv data/patents data/latex
    DATA = Path("tp-rag-student-version/data")

pdf_paths = sorted((DATA / "arxiv").glob("*.pdf"))
patent_paths = sorted((DATA / "patents").glob("*.txt"))
bib_paths = sorted((DATA / "latex").glob("*.bib"))
print(len(pdf_paths), "articles,", len(patent_paths), "brevets,", len(bib_paths), "bibliographies")
assert pdf_paths and patent_paths and bib_paths, "Corpus introuvable : vérifiez que le clonage a réussi."

# %% [markdown 15] ## 1. Modèles et fonctions du TP

# %% [cellule 17]
MODEL_NAME = "Qwen/Qwen3.5-4B"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
if LOAD_4BIT:  # 8 GB GPU: 4-bit NF4 weights (~3 GB instead of ~9 GB)
    from transformers import BitsAndBytesConfig
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=DTYPE)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, quantization_config=quantization, device_map=DEVICE)
else:
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=DTYPE, device_map=DEVICE)
embedder = SentenceTransformer(
    "google/embeddinggemma-2", device=DEVICE,
    model_kwargs={"dtype": torch.float32}, config_kwargs={"vision_config": None, "audio_config": None},
)
reranker = CrossEncoder("Qwen/Qwen3-Reranker-0.6B", device=DEVICE, model_kwargs={"dtype": DTYPE})

USAGE = []  # un enregistrement par appel au LLM


@torch.no_grad()
def generate(messages, max_new_tokens=300, tools=None, enable_thinking=False, agent="?", **gen_kwargs):
    """Génère la réponse de l'assistant (décodage glouton par défaut) et enregistre son coût dans USAGE."""
    start = time.time()
    inputs = tokenizer.apply_chat_template(
        messages, tools=tools, enable_thinking=enable_thinking, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    gen_kwargs = {"do_sample": False, "temperature": None, "top_p": None, "top_k": None, **gen_kwargs}
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, **gen_kwargs)
    new_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    USAGE.append({
        "agent": agent, "prompt_tokens": inputs["input_ids"].shape[1], "new_tokens": len(new_ids), "seconds": time.time() - start,
    })
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def generate_structured(messages, schema, max_retries=3, agent="?"):
    """Génère une réponse JSON validée par le modèle Pydantic `schema`."""
    fields = "\n".join(f"- {n} ({f.annotation.__name__}) : {f.description}" for n, f in schema.model_fields.items())
    instruction = f"\n\nRéponds uniquement avec un objet JSON contenant les champs :\n{fields}"
    messages = messages[:-1] + [{**messages[-1], "content": messages[-1]["content"] + instruction}]
    for attempt in range(max_retries):
        raw = generate(messages, agent=agent, **({"do_sample": True, "temperature": 0.7} if attempt else {}))
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            return schema.model_validate_json(match.group(0) if match else raw)
        except ValidationError:
            pass
    raise ValueError(f"Pas de JSON valide après {max_retries} tentatives : {raw}")


def usage_summary(records=None):
    """Coût par agent : nombre d'appels, tokens lus et générés, secondes."""
    frame = pd.DataFrame(records if records is not None else USAGE)
    if frame.empty:
        return frame
    summary = frame.groupby("agent").agg(
        appels=("seconds", "size"), tokens_lus=("prompt_tokens", "sum"), tokens_générés=("new_tokens", "sum"), secondes=("seconds", "sum"),
    )
    return summary.sort_values("secondes", ascending=False).round(1)

# %% [cellule 20]
def load_pages(path):
    pages = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", page.extract_text() or "")
        pages.append({"source": path.stem, "page": number, "text": re.sub(r"\s+", " ", text).strip()})
    return pages


def chunk_text(text, size=1000, overlap=200):
    chunks, current = [], []
    for word in text.split():
        if current and len(" ".join(current + [word])) > size:
            chunks.append(" ".join(current))
            while current and (len(" ".join(current)) > overlap or len(" ".join(current + [word])) > size):
                current.pop(0)
        current.append(word)
    return chunks + ([" ".join(current)] if current else [])


chroma = chromadb.EphemeralClient()

EMBEDDINGS_CACHE = CACHE_DIR / "embeddings"


def build_collection(name, chunks, titles, batch_size=2000):
    """Indexe des chunks `{"id", "text", métadonnées...}` ; les embeddings sont mis en cache sur Drive par collection."""
    ids = [c["id"] for c in chunks]
    cache = EMBEDDINGS_CACHE / f"{name}.npz"
    embeddings = None
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        if data["ids"].tolist() == ids:
            embeddings = data["embeddings"]
    if embeddings is None:
        embeddings = np.concatenate([  # par paquets de 8 : le LLM occupe déjà ~8 Go du GPU
            embed_passages([c["text"] for c in chunks[i : i + 8]], titles[i : i + 8]) for i in range(0, len(chunks), 8)
        ])
        EMBEDDINGS_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, ids=np.array(ids), embeddings=embeddings)
        print(f"{name} : embeddings calculés et mis en cache ({len(ids)} chunks)")
    else:
        print(f"{name} : embeddings chargés depuis le cache ({len(ids)} chunks)")

    if name in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(name)
    collection = chroma.create_collection(name, configuration={"hnsw": {"space": "cosine"}})
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=embeddings[start : start + batch_size],
            documents=[c["text"] for c in batch],
            metadatas=[{k: v for k, v in c.items() if k not in ("id", "text")} for c in batch],
        )
    return collection


def vector_search(query, k=5, where=None, index=None):
    index = collection if index is None else index
    result = index.query(query_embeddings=[embed_query(query)], n_results=k, where=where)
    rows = zip(result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0])
    return [{"id": i, "text": text, "score": 1 - distance, **meta} for i, text, meta, distance in rows]


def format_context(results):
    return "\n\n".join(f"[{i}] ({c['source']}, page {c['page']})\n{c['text']}" for i, c in enumerate(results, start=1))

# %% [cellule 23]
# --- Exercice 1 : embeddings (format « question answering » d'EmbeddingGemma)
def embed_passages(texts, titles):
    formatted = [f"title: {title} | text: {text}" for text, title in zip(texts, titles)]
    return embedder.encode(formatted, normalize_embeddings=True)


def embed_query(query):
    return embedder.encode(f"task: question answering | query: {query}", normalize_embeddings=True)


# --- Exercice 4 : reranking des 20 meilleurs candidats vectoriels
def rerank_search(query, k=5, n_candidates=20, where=None, index=None):
    candidates = vector_search(query, n_candidates, where=where, index=index)
    if not candidates:
        return []
    scores = reranker.predict([(query, c["text"]) for c in candidates], batch_size=8)
    return [{**candidates[i], "score": float(scores[i])} for i in np.argsort(scores)[::-1][:k]]


# --- Exercice 6 : outils sur les articles
# Modification par rapport au TP : `source` peut être un fragment du titre (find_article),
# car les agents recopient souvent un identifiant approximatif.
def search_articles(query: str, source: str = "") -> str:
    """Recherche des extraits d'articles scientifiques (en anglais) sur UN fait précis. Pour plusieurs faits, faire plusieurs recherches.

    Args:
        query: La question ou les mots-clés à rechercher, de préférence en anglais.
        source: Identifiant (ou fragment du titre) d'un article pour restreindre la recherche (facultatif).
    """
    where = None
    if source:
        found = find_article(source)
        if found is None:
            return f"Article inconnu : {source}. Utilise list_articles."
        where = {"source": found}
    results = rerank_search(query, 4, where=where)
    return format_context(results) if results else "Aucun extrait trouvé : reformule la recherche."


def list_articles() -> str:
    """Liste tous les articles du corpus avec leur identifiant et leur nombre de pages."""
    counts = Counter(p["source"] for p in pages)
    return "\n".join(f"{source} : {n} pages" for source, n in counts.most_common())


def read_page(source: str, page: str) -> str:
    """Lit le texte complet d'une page d'un article, par exemple pour obtenir le contexte autour d'un extrait.

    Args:
        source: Identifiant (ou fragment du titre) de l'article.
        page: Numéro de la page.
    """
    found = find_article(source)
    if found is None:
        return f"Article inconnu : {source}. Utilise list_articles."
    try:
        number = int(page)
    except (TypeError, ValueError):
        return f"Numéro de page invalide : {page!r}."
    text = next((p["text"] for p in pages if p["source"] == found and p["page"] == number), None)
    return f"({found}, page {number})\n{text}" if text else f"Page {page} introuvable dans {found}."


# --- Exercice 7 : appels d'outils ; `execute` prend maintenant les outils de l'agent en paramètre
TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>", re.DOTALL)
PARAMETER = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def parse_tool_calls(text):
    return [{"name": name, "arguments": dict(PARAMETER.findall(body))} for name, body in TOOL_CALL.findall(text)]


def call_tool(name, arguments, tools):
    """Une erreur (outil absent de la boîte de l'agent, mauvais argument) devient un message pour le modèle."""
    if name not in tools:
        return f"Erreur : outil « {name} » indisponible pour toi. Tes outils : {', '.join(tools)}."
    try:
        return str(tools[name](**arguments))
    except Exception as error:
        return f"Erreur lors de l'appel de {name} : {error}"


MAX_TOOL_CHARS = 2500  # sortie d'outil tronquée : sinon le contexte grossit à chaque appel (mémoire du T4)


def execute(call, tools):
    content = call_tool(call["name"], call["arguments"], tools)
    if len(content) > MAX_TOOL_CHARS:
        content = content[:MAX_TOOL_CHARS] + " [...] (sortie tronquée)"
    return {"role": "tool", "name": call["name"], "content": content}

# %% [markdown 24] ## 2. Les trois corpus

# %% [cellule 26]
TITLES = {path.stem: path.stem.replace("_", " ") for path in pdf_paths}
PDF_KEY = hashlib.md5("|".join(p.name for p in pdf_paths).encode()).hexdigest()
pages = cached_json("pages", PDF_KEY, lambda: [page for path in pdf_paths for page in load_pages(path)])  # PDF extraction, once
chunks = [
    {"id": f"{p['source']}-p{p['page']}-{i}", "source": p["source"], "page": p["page"], "text": text}
    for p in pages for i, text in enumerate(chunk_text(p["text"]))
]
collection = build_collection("articles", chunks, [TITLES[c["source"]] for c in chunks])
#print(len(pages), "pages,", collection.count(), "chunks")

# %% [markdown 27] ### 2.2 Brevets

# %% [cellule 29]
def strip_tags(text):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text))).strip()


def load_patent(path):
    patent = {"id": None, "date": None, "title": path.stem, "description": "", "claims": []}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 8:
            continue
        _, number, _, date, _, kind, _, text = parts[:8]
        patent["id"], patent["date"] = f"EP{number}", date
        if kind == "TITLE":
            patent["title"] = text.strip()
        elif kind == "DESCR":
            patent["description"] += strip_tags(text)
        elif kind == "CLAIM":
            patent["claims"] += [strip_tags(c) for c in re.findall(r"<claim-text>(.*?)</claim>", text, re.DOTALL)]
    return patent


PATENTS = {p["id"]: p for p in map(load_patent, patent_paths)}
patent_chunks = []
for p in PATENTS.values():
    for i, text in enumerate(chunk_text(p["description"])):
        patent_chunks.append({"id": f"{p['id']}-d{i}", "source": p["id"], "page": 0, "part": "description", "text": text})
    for n, claim in enumerate(p["claims"], start=1):
        for i, text in enumerate(chunk_text(claim)):
            patent_chunks.append({"id": f"{p['id']}-c{n}-{i}", "source": p["id"], "page": n, "part": "revendication", "text": text})
patent_index = build_collection("brevets", patent_chunks, [PATENTS[c["source"]]["title"] for c in patent_chunks])
#print(len(PATENTS), "brevets,", patent_index.count(), "chunks")

# %% [markdown 30] ### 2.3 Bibliographies

# %% [cellule 32]
def clean_latex(text):
    text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[{}~\\$]", " ", text)).strip()


def bib_field(body, name):
    match = re.search(rf"\b{name}\s*=\s*[{{\"](.+?)[}}\"]\s*,?\s*\n", body + "\n", re.IGNORECASE | re.DOTALL)
    return clean_latex(match.group(1)) if match else ""


def find_article(name):
    """Identifiant d'article le plus proche d'un nom approximatif (fragment, titre...)."""
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower().replace("&", "and")).strip()
    exact = [a for a in TITLES if norm(name) and norm(name) in norm(a)]
    if len(exact) == 1:
        return exact[0]
    best = max(TITLES, key=lambda a: difflib.SequenceMatcher(None, norm(name), norm(a)).ratio())
    return best if difflib.SequenceMatcher(None, norm(name), norm(best)).ratio() > 0.5 else None


def load_bibliography(bib_path):
    article = find_article(bib_path.stem)
    tex_path = bib_path.with_suffix(".tex")
    tex = tex_path.read_text(encoding="utf-8", errors="ignore") if tex_path.exists() else ""
    cited = Counter(
        key.strip() for keys in re.findall(r"\\\w*cite\w*\*?(?:\[[^\]]*\])*\{([^}]*)\}", tex) for key in keys.split(",")
    )
    text = bib_path.read_text(encoding="utf-8", errors="ignore")
    entries = []
    for match in re.finditer(r"^[ \t]*@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)(?=^[ \t]*@\w+\s*\{|\Z)", text, re.MULTILINE | re.DOTALL):
        kind, key, body = match.groups()
        if kind.lower() in {"string", "comment", "preamble"}:
            continue
        year = bib_field(body, "year") or next(iter(re.findall(r"\b(19\d\d|20\d\d)\b", body)[-1:]), "")
        entries.append({
            "article": article, "key": key, "title": bib_field(body, "title"), "author": bib_field(body, "author"),
            "year": int(year[:4]) if year[:4].isdigit() else None, "cited": cited.get(key, 0),
        })
    return entries


REFERENCES = pd.DataFrame([entry for path in bib_paths for entry in load_bibliography(path)])
tokenize = lambda text: re.findall(r"\w+", str(text).lower())
ref_bm25 = BM25Okapi([tokenize(f"{r.title} {r.author} {r.key}") for r in REFERENCES.itertuples()])
REFERENCES.groupby("article").agg(entrées=("key", "size"), citées=("cited", lambda c: (c > 0).sum()))

# %% [markdown 33] ## 3. Les outils des spécialistes

# %% [cellule 35]
ARTICLE_TOOLS = {f.__name__: f for f in (search_articles, list_articles, read_page)}


def find_patent(name):
    name = name.strip()
    if name.upper().replace(" ", "") in PATENTS:
        return name.upper().replace(" ", "")
    matches = [i for i, p in PATENTS.items() if name.lower() in p["title"].lower()]
    return matches[0] if len(matches) == 1 else None


def search_patents(query: str, patent: str = "") -> str:
    """Recherche des extraits de brevets européens (en anglais) sur UN fait précis.

    Args:
        query: La question ou les mots-clés à rechercher, de préférence en anglais.
        patent: Numéro du brevet (par exemple EP0608223) pour restreindre la recherche (facultatif).
    """
    where = None
    if patent:
        found = find_patent(patent)
        if found is None:
            return f"Brevet inconnu : {patent}. Utilise list_patents."
        where = {"source": found}
    results = vector_search(query, 4, where=where, index=patent_index)
    return "\n\n".join(
        f"[{i}] ({c['source']}, {c['part']}{' ' + str(c['page']) if c['page'] else ''})\n{c['text']}" for i, c in enumerate(results, start=1)
    )


def list_patents() -> str:
    """Liste les brevets du corpus : numéro, date de publication, titre, nombre de revendications."""
    return "\n".join(f"- {p['id']} ({p['date']}) : {p['title']} [{len(p['claims'])} revendications]" for p in PATENTS.values())


def read_claims(patent: str, first: str = "1", last: str = "3") -> str:
    """Lit les revendications d'un brevet (ce qu'il protège). La revendication 1 est la plus générale.

    Args:
        patent: Numéro du brevet (par exemple EP0608223) ou fragment de son titre.
        first: Numéro de la première revendication à lire.
        last: Numéro de la dernière revendication à lire.
    """
    found = find_patent(patent)
    if found is None:
        return f"Brevet inconnu : {patent}. Utilise list_patents."
    claims = PATENTS[found]["claims"][int(first) - 1 : int(last)]
    if not claims:
        return f"Aucune revendication {first}-{last} pour {found} ({len(PATENTS[found]['claims'])} au total)."
    return "\n\n".join(f"Revendication {n} : {c}" for n, c in enumerate(claims, start=int(first)))


PATENT_TOOLS = {f.__name__: f for f in (search_patents, list_patents, read_claims)}


def format_references(rows):
    return "\n".join(
        f"- {r.article} / {r.key} ({int(r.year) if pd.notna(r.year) else 'année ?'}) : {r.title[:200]} ; {r.author[:80] or 'auteurs ?'} [cité {r.cited} fois]"
        for r in rows.itertuples()
    )


def search_references(query: str, article: str = "") -> str:
    """Recherche des références bibliographiques (titre, auteurs) citées par les articles du corpus.

    Args:
        query: Mots-clés (titre, nom d'auteur, sujet), en anglais.
        article: Identifiant ou fragment du titre de l'article dont on cherche les références (facultatif).
    """
    scores = pd.Series(ref_bm25.get_scores(tokenize(query)), index=REFERENCES.index)
    if article:
        found = find_article(article)
        if found is None:
            return f"Article inconnu : {article}. Utilise list_articles."
        scores = scores[REFERENCES["article"] == found]
    best = scores[scores > 0].sort_values(ascending=False).index[:5]
    return format_references(REFERENCES.loc[best]) if len(best) else "Aucune référence trouvée."


def most_cited(article: str, n: str = "5") -> str:
    """Donne les références les plus souvent citées dans le texte d'un article.

    Args:
        article: Identifiant ou fragment du titre de l'article.
        n: Nombre de références à renvoyer.
    """
    found = find_article(article)
    rows = REFERENCES[REFERENCES["article"] == found]
    if rows.empty:
        return f"Pas de bibliographie disponible pour : {article}."
    return format_references(rows.sort_values("cited", ascending=False).head(int(n)))


def reference_stats(article: str) -> str:
    """Statistiques sur la bibliographie d'un article : nombre de références, références citées, années.

    Args:
        article: Identifiant ou fragment du titre de l'article.
    """
    found = find_article(article)
    rows = REFERENCES[REFERENCES["article"] == found]
    if rows.empty:
        return f"Pas de bibliographie disponible pour : {article}."
    years = rows["year"].dropna()
    return (
        f"{found} : {len(rows)} références, dont {(rows['cited'] > 0).sum()} citées dans le texte. "
        f"Années : {int(years.min())}-{int(years.max())}, médiane {int(years.median())}."
    )


BIB_TOOLS = {f.__name__: f for f in (search_references, most_cited, reference_stats)}

# Démonstration
#print(read_claims("EP0615422", "1", "1")[:300], "\n")
#print(most_cited("Multi-Agent", "3"), "\n")
#print(reference_stats("quantum states"), "\n")
#print(search_patents("measurement of blood pressure")[:500])

# %% [markdown 36] ## 4. Votre équipe d'agents

# %% [markdown 37] ### 4.1 Briques communes

# %% [cellule 39]
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import field_validator

CITATION = re.compile(r"\[(article|brevet|réf)\s*:\s*([^\]]+)\]")  # même format que l'évaluation (partie 5)

CITATION_RULES = (
    "Format des citations, obligatoire : [article:<identifiant>, p. <page>] pour un article, "
    "[brevet:<numéro>] pour un brevet, [réf:<identifiant de l'article>/<clé>] pour une référence bibliographique."
)
BUDGET_MESSAGE = "Budget d'outils épuisé : conclus maintenant avec les informations déjà obtenues."
ARTICLE_TOOL_NAMES, PATENT_TOOL_NAMES, BIB_TOOL_NAMES = set(ARTICLE_TOOLS), set(PATENT_TOOLS), set(BIB_TOOLS)


PATENT_WITHOUT_PREFIX = re.compile(r"\[\s*(EP\s?\d{7})[^\]]*\]")


def normalize_citations(text):
    """Panne observée : « [EP0615422, description] » au lieu de « [brevet:EP0615422] » ; on corrige le format dans le code."""
    return PATENT_WITHOUT_PREFIX.sub(lambda m: f"[brevet:{m.group(1).replace(' ', '')}]", text)


def event(agent, action, detail=""):
    return {"agent": agent, "action": action, "detail": str(detail)}


def format_call(call):
    args = ", ".join(f"{k}={str(v).strip()!r}" for k, v in call["arguments"].items())
    return f"{call['name']}({args[:150]})"


MAX_CALLS_PER_STEP = 2  # le modèle lance parfois 5 read_page d'un coup : le budget compterait des tours, pas des appels


def tool_loop(system, task, tools, agent, max_steps, max_new_tokens=500):
    """Boucle d'agent du TP : au plus `max_steps` tours d'outils, puis réponse forcée sans outils."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": task}]
    calls, observations = [], []
    for step in range(max_steps + 1):
        last = step == max_steps
        if last:
            messages.append({"role": "user", "content": BUDGET_MESSAGE})
        reply = generate(messages, max_new_tokens=max_new_tokens, tools=None if last else list(tools.values()), agent=agent)
        messages.append({"role": "assistant", "content": reply})
        step_calls = [] if last else parse_tool_calls(reply)[:MAX_CALLS_PER_STEP]
        if not step_calls:
            return {"answer": normalize_citations(TOOL_CALL.sub("", reply).strip()), "calls": calls, "observations": observations}
        for call in step_calls:
            result = execute(call, tools)
            messages.append(result)
            calls.append(call)
            observations.append({"call": call, "content": result["content"]})


def consulted_sources(observations):
    """Sources effectivement lues : articles, brevets, références ; les listes complètes du corpus sont ignorées."""
    found = set()
    for obs in observations:
        name, arguments, content = obs["call"]["name"], obs["call"]["arguments"], obs["content"]
        if name in {"list_articles", "list_patents"}:
            continue
        if name in ARTICLE_TOOL_NAMES:
            found |= {f"article:{s}" for s in TITLES if s in content}
        elif name in PATENT_TOOL_NAMES:
            found |= {f"brevet:{p}" for p in re.findall(r"\bEP\d{7}\b", content)}
            patent = find_patent(arguments.get("patent", "")) if arguments.get("patent") else None
            if patent and not content.startswith("Brevet inconnu"):
                found.add(f"brevet:{patent}")
        elif name in BIB_TOOL_NAMES:
            found |= {f"réf:{a}/{k}" for a, k in re.findall(r"^- (\S+) / (\S+) \(", content, re.MULTILINE)}
            article = find_article(arguments["article"]) if arguments.get("article") else None
            if article and not content.startswith(("Article inconnu", "Pas de bibliographie")):
                found.add(f"réf:{article}")
    return found


def source_recall(expected, consulted):
    """Part des sources attendues (« type:fragment ») présentes parmi les sources consultées."""
    if not expected:
        return float("nan")

    def hit(source):
        kind, fragment = source.split(":", 1)
        return any(c.split(":", 1)[0] == kind and fragment.lower() in c.lower() for c in consulted)

    return float(np.mean([hit(source) for source in expected]))

# %% [markdown 40] ### 4.2 La référence : l'agent unique du TP, avec les neuf outils

# %% [cellule 42]
ALL_TOOLS = {**ARTICLE_TOOLS, **PATENT_TOOLS, **BIB_TOOLS}
SINGLE_MAX_STEPS = 12
NOTE_RULES = (
    "La note est en français, d'une page au plus (250 mots environ), et chaque phrase se termine par au moins une citation. "
    + CITATION_RULES
)
SINGLE_SYSTEM = (
    "Tu es un assistant de veille scientifique. Tes outils couvrent trois corpus : 10 articles de synthèse, 25 brevets européens "
    "et les bibliographies de 9 synthèses. Réponds uniquement à partir des outils, jamais de tes connaissances : "
    "décompose la question, fais une recherche par fait, en anglais. Termine par une note de synthèse qui répond à la question. "
    + NOTE_RULES
)


def run_single(question):
    start, first = time.time(), len(USAGE)
    result = tool_loop(SINGLE_SYSTEM, question, ALL_TOOLS, "agent unique", SINGLE_MAX_STEPS, max_new_tokens=700)
    return {
        "note": result["answer"], "reports": [], "calls": result["calls"],
        "trace": [event("agent unique", f"outil {format_call(c)}") for c in result["calls"]] + [event("agent unique", "note", result["answer"])],
        "sources": consulted_sources(result["observations"]), "usage": USAGE[first:], "seconds": time.time() - start,
    }

# %% [markdown 43] ### 4.3 L'équipe : un superviseur dynamique

# %% [cellule 45]
MAX_SPECIALIST_STEPS = 4
MAX_DELEGATIONS = 6
MAX_REVISIONS = 1
MAX_CHECKS = 6  # citations vérifiées par le relecteur
TRANSMISSION = "rapport"  # "rapport" : rapport du spécialiste ; "extraits" : sorties brutes des outils (variante de transmission)

ROLES = {
    "articles": ("spécialiste articles", ARTICLE_TOOLS, "les 10 articles de synthèse scientifiques"),
    "brevets": ("spécialiste brevets", PATENT_TOOLS, "les 25 brevets européens"),
    "bibliographie": ("spécialiste bibliographie", BIB_TOOLS, "les bibliographies de 9 synthèses : références, auteurs, nombre de citations"),
}


class TeamState(TypedDict):
    question: str
    reports: Annotated[list, operator.add]
    trace: Annotated[list, operator.add]
    next: dict
    plan: dict
    delegations: int
    note: str
    review: str
    revisions: int


def initial_state(question):
    return {"question": question, "reports": [], "trace": [], "next": {}, "plan": {}, "delegations": 0, "note": "", "review": "", "revisions": 0}


# --- Spécialistes
def specialist_system(key):
    return (
        f"Tu es un spécialiste d'une équipe de veille scientifique. Ton domaine : {ROLES[key][2]}. "
        "Tu traites UNE sous-question, uniquement avec tes outils, jamais avec tes connaissances. Cherche en anglais, une recherche par fait. "
        "Termine par un rapport en français : un fait par ligne, chacun suivi de sa citation. " + CITATION_RULES
        + " Si tu ne trouves pas, écris : Non trouvé. N'écris pas de note de synthèse."
    )


def run_specialist(key, task):
    agent, tools, _ = ROLES[key]
    result = tool_loop(specialist_system(key), task, tools, agent, MAX_SPECIALIST_STEPS)
    return {"agent": key, "task": task, "report": result["answer"], "calls": result["calls"], "observations": result["observations"]}


def transmitted(report):
    """Ce que le rédacteur reçoit d'un spécialiste."""
    if TRANSMISSION == "extraits":
        return "\n\n".join(o["content"] for o in report["observations"])[:4000] or "(aucun extrait)"
    return report["report"]


def report_event(report):
    tools_used = "; ".join(format_call(c) for c in report["calls"]) or "aucun outil"
    return event(ROLES[report["agent"]][0], f"{len(report['calls'])} appel(s) d'outils : {tools_used}", report["report"])


# --- Superviseur
class Delegation(BaseModel):
    agent: Literal["articles", "brevets", "bibliographie", "rédacteur"] = Field(
        description="articles, brevets ou bibliographie pour déléguer ; rédacteur quand les rapports suffisent"
    )
    task: str = Field(description="Sous-question précise pour ce spécialiste (chaîne vide pour le rédacteur)")

    @field_validator("agent", mode="before")
    @classmethod
    def normalize_agent(cls, value):
        """Tolère les variantes courantes du petit modèle (sans accent, au singulier, en anglais)."""
        value = str(value).strip().lower()
        aliases = {"redacteur": "rédacteur", "writer": "rédacteur", "article": "articles", "brevet": "brevets", "patents": "brevets", "bibliography": "bibliographie"}
        return aliases.get(value, value)


SUPERVISOR_SYSTEM = (
    "Tu es le superviseur d'une équipe de veille scientifique. Tu ne cherches rien toi-même : tu délègues. "
    "Spécialistes : " + " ; ".join(f"{key} ({scope})" for key, (_, _, scope) in ROLES.items()) + ". "
    "À chaque tour, confie UNE sous-question précise au spécialiste concerné, sans refaire une tâche déjà faite. "
    "Quand les rapports permettent de répondre à toute la question, choisis rédacteur."
)


def same_task(a, b):
    return difflib.SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio() > 0.9


def supervisor_node(state):
    if state["delegations"] >= MAX_DELEGATIONS:
        return {"next": {"agent": "rédacteur", "task": ""}, "trace": [event("superviseur", "budget de délégations atteint : passage au rédacteur")]}
    done = "\n".join(f"- {r['agent']} : « {r['task']} » → {r['report'][:500]}" for r in state["reports"]) or "(aucun rapport)"
    critique = f"\n\nLe relecteur a renvoyé la note :\n{state['review']}\nFais vérifier ou compléter ces points, ou choisis rédacteur." if state["review"] else ""
    prompt = f"Question : {state['question']}\n\nRapports déjà reçus :\n{done}{critique}\n\nQue fais-tu maintenant ?"
    try:
        decision = generate_structured([{"role": "system", "content": SUPERVISOR_SYSTEM}, {"role": "user", "content": prompt}], Delegation, agent="superviseur")
    except ValueError:
        return {"next": {"agent": "rédacteur", "task": ""}, "trace": [event("superviseur", "décision invalide : passage au rédacteur")]}
    if decision.agent in ROLES and any(r["agent"] == decision.agent and same_task(r["task"], decision.task) for r in state["reports"]):
        return {"next": {"agent": "rédacteur", "task": ""}, "trace": [event("superviseur", f"délégation répétée refusée ({decision.agent})", decision.task)]}
    return {"next": decision.model_dump(), "trace": [event("superviseur", f"délègue à {decision.agent}", decision.task)]}


def specialist_node(state):
    report = run_specialist(state["next"]["agent"], state["next"]["task"])
    return {"reports": [report], "delegations": state["delegations"] + 1, "trace": [report_event(report)]}


def route_supervisor(state) -> Literal["specialist", "writer"]:
    return "specialist" if state["next"].get("agent") in ROLES else "writer"


# --- Rédacteur : il ne voit que la question et les rapports
WRITER_SYSTEM = (
    "Tu es le rédacteur d'une équipe de veille scientifique. Tu écris une note de synthèse qui répond à la question "
    "à partir des SEULS rapports des spécialistes : recopie leurs citations, n'ajoute aucune information absente des rapports, "
    "et signale ce qui manque. " + NOTE_RULES
)


def writer_node(state):
    reports = "\n\n".join(f"Rapport du spécialiste {r['agent']} (tâche : {r['task']}) :\n{transmitted(r)}" for r in state["reports"])
    critique = f"\n\nLe relecteur a relevé ces problèmes dans ta note précédente ; corrige-les :\n{state['review']}" if state["review"] else ""
    prompt = f"Question : {state['question']}\n\n{reports or '(aucun rapport)'}{critique}\n\nÉcris la note."
    note = normalize_citations(generate([{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": prompt}], max_new_tokens=700, agent="rédacteur"))
    return {"note": note, "trace": [event("rédacteur", "note" + (" corrigée" if state["review"] else ""), note)]}


# --- Relecteur : il relit les sources citées
class Check(BaseModel):
    reason: str = Field(description="Justification en une phrase")
    supported: bool = Field(description="true si le texte source appuie l'affirmation")


def note_claims(note):
    """(phrase, type, cible) pour chaque citation, et les phrases sans citation."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?![^\[]*\])|\n+", note) if len(s.strip()) > 40]
    claims = [(CITATION.sub("", s).strip(), kind, target.strip()) for s in sentences for kind, target in CITATION.findall(s)]
    return claims, [s for s in sentences if not CITATION.search(s)]


def read_cited_source(kind, target):
    """Le texte que désigne une citation : la page d'article, le brevet (titre, revendications, début de la description), la référence."""
    if kind == "article":
        name, _, page = target.partition(", p.")
        source = find_article(name)
        if source is None or not page.strip().isdigit():
            return None
        return next((p["text"] for p in pages if p["source"] == source and p["page"] == int(page)), None)
    if kind == "brevet":
        patent = find_patent(target.split(",")[0])
        if patent is None:
            return None
        p = PATENTS[patent]
        return f"{p['title']}\n" + "\n".join(p["claims"][:3]) + "\n" + p["description"][:3000]
    article, _, key = target.partition("/")
    rows = REFERENCES[(REFERENCES["article"] == find_article(article)) & (REFERENCES["key"] == key.strip())]
    return None if rows.empty else format_references(rows)


def reviewer_node(state):
    if state["revisions"] >= MAX_REVISIONS:
        return {"review": "", "trace": [event("relecteur", "révision déjà demandée : note acceptée")]}
    claims, uncited = note_claims(state["note"])
    problems = [f"- Phrase sans citation : « {s[:150]} »" for s in uncited]
    for claim, kind, target in claims[:MAX_CHECKS]:
        source = read_cited_source(kind, target)
        if source is None:
            problems.append(f"- « {claim[:150]} » : source [{kind}:{target}] introuvable (identifiant, page ou clé incorrects).")
            continue
        verdict = generate_structured([{"role": "user", "content": (
            f"Texte source :\n{source[:5000]}\n\nAffirmation : {claim}\n\nLe texte source appuie-t-il cette affirmation ?"
        )}], Check, agent="relecteur")
        if not verdict.supported:
            problems.append(f"- « {claim[:150]} » : non appuyé par [{kind}:{target}] ({verdict.reason})")
    if not problems:
        return {"review": "", "trace": [event("relecteur", f"note acceptée ({min(len(claims), MAX_CHECKS)} citations vérifiées)")]}
    review = "\n".join(problems)
    return {"review": review, "revisions": state["revisions"] + 1, "trace": [event("relecteur", f"renvoie au travail : {len(problems)} problème(s)", review)]}


def route_review(state) -> Literal["rework", "end"]:
    return "rework" if state["review"] else "end"


def build_team(with_reviewer=True):
    graph = StateGraph(TeamState)
    graph.add_node("supervisor", supervisor_node)
    graph.add_node("specialist", specialist_node)
    graph.add_node("writer", writer_node)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route_supervisor, {"specialist": "specialist", "writer": "writer"})
    graph.add_edge("specialist", "supervisor")
    if with_reviewer:
        graph.add_node("reviewer", reviewer_node)
        graph.add_edge("writer", "reviewer")
        graph.add_conditional_edges("reviewer", route_review, {"rework": "supervisor", "end": END})
    else:
        graph.add_edge("writer", END)
    return graph.compile()


def run_team(graph, question):
    start, first = time.time(), len(USAGE)
    state = graph.invoke(initial_state(question), {"recursion_limit": 60})
    return {
        "note": state["note"], "reports": state["reports"], "trace": state["trace"],
        "calls": [c for r in state["reports"] for c in r["calls"]],
        "sources": consulted_sources([o for r in state["reports"] for o in r["observations"]]),
        "usage": USAGE[first:], "seconds": time.time() - start,
    }


team = build_team()
team_without_reviewer = build_team(with_reviewer=False)
print(team.get_graph().draw_mermaid())

# %% [markdown 46] ### 4.4 Variante : la chaîne fixe (planifier, chercher, rédiger, relire)

# %% [cellule 48]
class Plan(BaseModel):
    articles: str = Field(description="Sous-question pour le spécialiste des articles de synthèse, ou chaîne vide s'il est inutile")
    brevets: str = Field(description="Sous-question pour le spécialiste des brevets, ou chaîne vide s'il est inutile")
    bibliographie: str = Field(description="Sous-question pour le spécialiste des bibliographies, ou chaîne vide s'il est inutile")


PLANNER_SYSTEM = (
    "Tu es le planificateur d'une équipe de veille scientifique. Spécialistes : "
    + " ; ".join(f"{key} ({scope})" for key, (_, _, scope) in ROLES.items())
    + ". Écris une sous-question précise pour chaque spécialiste utile à la question, et une chaîne vide pour les autres."
)


def planner_node(state):
    try:
        plan = generate_structured(
            [{"role": "system", "content": PLANNER_SYSTEM}, {"role": "user", "content": f"Question : {state['question']}"}], Plan, agent="planificateur"
        ).model_dump()
    except ValueError:
        plan = {}
    tasks = {key: task for key, task in plan.items() if task.strip()} or {"articles": state["question"]}
    return {"plan": tasks, "trace": [event("planificateur", f"plan : {list(tasks)}", tasks)]}


def dispatch(state):
    return [Send("specialist_task", {"key": key, "task": task}) for key, task in state["plan"].items()]


def specialist_task_node(payload):
    report = run_specialist(payload["key"], payload["task"])
    return {"reports": [report], "trace": [report_event(report)]}


def build_chain(with_reviewer=True):
    graph = StateGraph(TeamState)
    graph.add_node("planner", planner_node)
    graph.add_node("specialist_task", specialist_task_node)
    graph.add_node("writer", writer_node)
    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", dispatch, ["specialist_task"])
    graph.add_edge("specialist_task", "writer")
    if with_reviewer:
        graph.add_node("reviewer", reviewer_node)
        graph.add_edge("writer", "reviewer")
        graph.add_conditional_edges("reviewer", route_review, {"rework": "writer", "end": END})
    else:
        graph.add_edge("writer", END)
    return graph.compile()


chain = build_chain()
print(chain.get_graph().draw_mermaid())

# %% [markdown 49] ### 4.5 Une exécution commentée

# %% [cellule 51]
MAST = {
    "FM-1.1": "non-respect de la consigne (spécification)",
    "FM-1.2": "agent qui sort de son rôle (spécification)",
    "FM-1.3": "répétition d'étape (spécification)",
    "FM-1.5": "conditions d'arrêt ignorées (spécification)",
    "FM-2.4": "information perdue dans une transmission (désalignement entre agents)",
    "FM-3.1": "arrêt prématuré (vérification)",
    "FM-3.3": "vérification incorrecte (vérification)",
}


def show_trace(result):
    for step in result["trace"]:
        detail = step["detail"].replace("\n", " ")
        print(f"[{step['agent']}] {step['action']}" + (f"\n    {detail[:400]}" if detail else ""))
    print(f"\n{len(result['usage'])} appels au LLM, {result['seconds']:.0f} s | sources consultées : {sorted(result['sources'])}")


def detect_failures(result, item=None):
    """Pannes de coordination repérées automatiquement, avec leur code MAST."""
    failures = []
    actions = [step["action"] for step in result["trace"]]
    if any(a.startswith("délégation répétée") for a in actions):
        failures.append(("FM-1.3", "le superviseur a redemandé une tâche déjà faite"))
    if any(a.startswith("budget de délégations atteint") for a in actions):
        failures.append(("FM-1.5", "le superviseur n'a pas conclu avant la limite de délégations"))
    for report in result["reports"]:
        if not report["calls"] and "non trouvé" not in report["report"].lower():
            failures.append(("FM-1.2", f"le spécialiste {report['agent']} a répondu sans aucun outil"))
    reported = " ".join(r["report"] for r in result["reports"]).lower()
    claims, uncited = note_claims(result["note"])
    if uncited:
        failures.append(("FM-1.1", f"{len(uncited)} phrase(s) de la note sans citation"))
    if result["reports"]:
        invented = {t for _, kind, t in claims if t.split(",")[0].split("/")[0].strip().lower()[:12] not in reported}
        if invented:
            failures.append(("FM-1.2", f"le rédacteur cite des sources absentes des rapports : {sorted(invented)[:3]}"))
        lost = {t for r in result["reports"] for _, t in CITATION.findall(r["report"])} - {t for _, _, t in claims}
        if lost:
            failures.append(("FM-2.4", f"{len(lost)} citation(s) des rapports absente(s) de la note, ex. {sorted(lost)[:2]}"))
    if item is not None:
        needed = {s.split(":")[0] for s in item["sources"]}
        consulted = {s.split(":")[0] for s in result["sources"]}
        if needed - consulted:
            failures.append(("FM-3.1", f"corpus jamais consulté : {sorted(needed - consulted)}"))
    return [{"code": code, "catégorie": MAST[code], "détail": detail} for code, detail in failures]


# Exécution de démonstration (≈ 6 min, désactivée) : la trace commentée d'une exécution complète est exportée en partie 5.4.
# demo_question = "Le corpus contient-il à la fois un article et un brevet sur la mesure de la pression dans le corps humain ? Comparez ce qu'ils mesurent et comment."
# demo_run = run_team(team, demo_question)
# show_trace(demo_run)
# print("\n" + demo_run["note"])
# pd.DataFrame(detect_failures(demo_run))

# %% [markdown 52] ## 5. Évaluation

# %% [cellule 54]
QUESTIONS = [
    {
        "question": "Le corpus contient-il à la fois un article et un brevet sur la mesure de la pression dans le corps humain ? Comparez ce qu'ils mesurent et comment.",
        "sources": ["article:Blood_Pressure", "brevet:EP0615422"],
        "facts": ["La synthèse porte sur la mesure de la pression artérielle et ses biais", "Le brevet EP0615422 porte sur un appareil de mesure de la pression auriculaire (atrial pressure)"],
    },
    {
        "question": "Quelle est la référence la plus citée par la synthèse sur l'apprentissage par renforcement multi-agent, et quel rôle joue-t-elle dans la synthèse ?",
        "sources": ["réf:Multi-Agent", "article:Multi-Agent"],
        "facts": ["Human-level control through deep reinforcement learning (DQN), Mnih et al., 2015", "Elle est citée 26 fois"],
    },
    {
        "question": "Quels brevets du corpus relèvent de la biologie moléculaire ou du génie génétique ?",
        "sources": ["brevet:EP0600893", "brevet:EP0600877", "brevet:EP0668908", "brevet:EP0636181", "brevet:EP0600865"],
        "facts": ["Expression de gènes chez les bacilles (EP0600893)", "Sélection de ribozymes (EP0600877)", "Séquences d'ADN de nématode pour le diagnostic (EP0668908)", "Gène de l'oxalate oxydase chez les plantes (EP0636181)", "Production de xylanase (EP0600865)"],
    },
    {
        "question": "Selon la synthèse sur les réseaux électriques intelligents définis par logiciel, quel a été le premier contrôleur OpenFlow et quand est-il sorti ? Sa bibliographie cite-t-elle l'article qui l'a présenté, et combien de fois ?",
        "sources": ["article:Smart_Grid", "réf:Smart_Grid"],
        "facts": ["Le premier contrôleur OpenFlow est NOX, sorti en 2008 (page 7)", "La bibliographie contient « NOX: towards an operating system for networks » (Gude et al., 2008)", "Cette référence est citée 1 fois"],
    },
    {
        "question": "Combien de questions ouvertes la synthèse sur la complexité de l'apprentissage des états quantiques dégage-t-elle, et quelle est la référence la plus citée de sa bibliographie ?",
        "sources": ["article:quantum_states", "réf:quantum_states"],
        "facts": ["La synthèse dégage 25 questions ouvertes", "La référence la plus citée est « Optimal algorithms for learning quantum phase states » (Arunachalam, Bravyi, Dutt et Yoder, 2022)", "Elle est citée 8 fois"],
    },
    {
        "question": "Combien de catégories clés de métriques HELM identifie-t-il selon la synthèse sur le Complex QA, et quelle place l'article de HELM occupe-t-il dans la bibliographie de cette synthèse ?",
        "sources": ["article:Complex_QA", "réf:Complex_QA"],
        "facts": ["HELM identifie 7 catégories clés de métriques : exactitude, calibration, robustesse, équité, biais, toxicité, efficacité (page 15)", "« Holistic Evaluation of Language Models » (Liang et al., 2022) est la référence la plus citée de la synthèse", "Elle est citée 13 fois"],
    },
    {
        "question": "Quels brevets du corpus décrivent un dispositif médical, et lequel est le plus proche du sujet de la synthèse sur la mesure de la pression artérielle ?",
        "sources": ["brevet:EP0615422", "brevet:EP0605422", "brevet:EP0608223", "article:Blood_Pressure"],
        "facts": ["EP0615422 : appareil qui mesure la pression auriculaire gauche moyenne avec une sonde à ballonnet placée dans l'œsophage", "EP0605422 : seringue de sécurité qui évite les piqûres d'aiguille accidentelles", "EP0608223 : bandage élastique", "Le plus proche de la synthèse est EP0615422, qui mesure lui aussi une pression sanguine"],
    },
    {
        "question": "Le corpus contient-il un article sur les communications par ondes millimétriques et un brevet sur le rayonnement électromagnétique ? Que fait chacun ?",
        "sources": ["article:Railway", "brevet:EP0600143"],
        "facts": ["La synthèse porte sur les surfaces intelligentes reconfigurables (RIS) pour les communications ferroviaires", "Les ondes millimétriques subissent de fortes pertes de pénétration qui limitent leur couverture (page 1)", "Le brevet EP0600143 décrit un moniteur de rayonnement électromagnétique, porté par une personne ou fixe, qui alerte en cas de niveau dangereux"],
    },
    {
        "question": "Quel pays a adopté le premier le ciblage d'inflation selon la synthèse macroéconomique, et quelle est la référence la plus citée de sa bibliographie ?",
        "sources": ["article:Inflation", "réf:Inflation"],
        "facts": ["La Nouvelle-Zélande, en 1990, suivie du Canada (1991) et du Royaume-Uni (1992) (page 2)", "La référence la plus citée est Mishkin (2000), « Inflation Targeting in Emerging Market Countries »", "Elle est citée 5 fois"],
    },
    {
        "question": "Entre la synthèse sur l'apprentissage par renforcement multi-agent et celle sur le chargement des porte-conteneurs, laquelle a la référence la plus citée, et combien de fois ? Que désigne le sigle OOG dans la seconde ?",
        "sources": ["réf:Multi-Agent", "réf:Stowage", "article:Stowage"],
        "facts": ["La référence la plus citée de la synthèse multi-agent est DQN (Mnih et al., 2015), citée 26 fois", "La référence la plus citée de la synthèse sur les porte-conteneurs est Pacino et al. (2011), citée 27 fois", "C'est donc la synthèse sur les porte-conteneurs (27 contre 26)", "OOG signifie Out-of-Gauge : des conteneurs hors gabarit (page 6)"],
    },
]
for item in QUESTIONS:
    item["type"] = " + ".join(sorted({source.split(":")[0] for source in item["sources"]}))
pd.DataFrame(QUESTIONS)[["type", "question"]]

# %% [markdown 55] ### 5.2 Outils d'évaluation (fournis)

# %% [cellule 57]
CITATION = re.compile(r"\[(article|brevet|réf)\s*:\s*([^\]]+)\]")


class Support(BaseModel):
    reason: str = Field(description="Justification en une phrase")
    supported: bool = Field(description="true si le texte source appuie l'affirmation")


class Presence(BaseModel):
    present: bool = Field(description="true si la note contient cette information, même formulée autrement")


def extract_citations(note):
    """Liste de (phrase, type, cible) pour chaque citation de la note."""
    found = []
    for sentence in re.split(r"(?<=[.!?])\s+(?![^\[]*\])|\n+", note):  # sans couper à l'intérieur d'une citation
        for kind, target in CITATION.findall(sentence):
            found.append((re.sub(r"\s+([.,;!?])", r"\1", CITATION.sub("", sentence)).strip(), kind, target.strip()))
    return found


def cited_text(kind, target, claim):
    """Le texte auquel renvoie une citation (ou None si elle ne désigne rien)."""
    if kind == "article":
        name, _, page = target.partition(", p.")
        source = find_article(name)
        if source is None:
            return None
        if page.strip().isdigit():
            return next((p["text"] for p in pages if p["source"] == source and p["page"] == int(page)), None)
        return format_context(vector_search(claim, 3, where={"source": source}))
    if kind == "brevet":
        patent = find_patent(target.split(",")[0])
        return None if patent is None else "\n\n".join(c["text"] for c in vector_search(claim, 3, where={"source": patent}, index=patent_index))
    article, _, key = target.partition("/")
    rows = REFERENCES[(REFERENCES["article"] == find_article(article)) & (REFERENCES["key"] == key.strip())]
    return None if rows.empty else format_references(rows)


def citation_precision(note):
    """Proportion des citations dont la source appuie la phrase ; détail par citation."""
    rows = []
    for claim, kind, target in extract_citations(note):
        source = cited_text(kind, target, claim)
        if source is None:
            rows.append({"phrase": claim, "citation": f"{kind}:{target}", "supported": False, "reason": "source introuvable"})
            continue
        verdict = generate_structured([{"role": "user", "content": (
            f"Texte source :\n{source[:6000]}\n\nAffirmation : {claim}\n\nLe texte source appuie-t-il cette affirmation ?"
        )}], Support, agent="juge")
        rows.append({"phrase": claim, "citation": f"{kind}:{target}", "supported": verdict.supported, "reason": verdict.reason})
    detail = pd.DataFrame(rows, columns=["phrase", "citation", "supported", "reason"])
    return (detail["supported"].mean() if len(detail) else 0.0), detail


def fact_coverage(note, facts):
    present = [
        generate_structured([{"role": "user", "content": f"Note :\n{note}\n\nInformation : {fact}\n\nLa note contient-elle cette information ?"}],
                            Presence, agent="juge").present
        for fact in facts
    ]
    return float(np.mean(present)) if facts else float("nan")


# Démonstration du juge sur une note écrite à la main (désactivée : précision 0.50, couverture 0.5 lors de la vérification)
# demo = ("Le brevet EP0615422 décrit un appareil de mesure de la pression auriculaire [brevet:EP0615422]. "
#         "La synthèse sur la pression artérielle a été publiée en 1850 [article:Blood_Pressure, p. 1].")
# precision, detail = citation_precision(demo)
# print(f"précision des citations : {precision:.2f}", "| couverture :", fact_coverage(demo, QUESTIONS[0]["facts"]))
# detail

# %% [markdown 58] ### 5.3 Votre protocole

# %% [cellule 60]
# Protocole : chaque système répond à chaque question ; chaque note est évaluée par le juge.
# Résultats sauvegardés sur le Drive (RESULTS_PATH), une ligne par exécution.

SYSTEMS = {
    "agent unique": run_single,
    "équipe (superviseur)": lambda q: run_team(team, q),
    "équipe sans relecteur": lambda q: run_team(team_without_reviewer, q),
    "chaîne fixe": lambda q: run_team(chain, q),
}


def load_results():
    return read_jsonl(RESULTS_PATH)


def evaluate_run(system_name, item):
    result = SYSTEMS[system_name](item["question"])
    precision, detail = citation_precision(result["note"])
    usage = pd.DataFrame(result["usage"])
    return {
        "système": system_name, "type": item["type"], "question": item["question"], "note": result["note"],
        "précision citations": float(precision), "couverture": float(fact_coverage(result["note"], item["facts"])),
        "rappel sources": source_recall(item["sources"], result["sources"]),
        "citations": len(detail), "citations fausses": int((~detail["supported"].astype(bool)).sum()),
        "appels LLM": len(usage), "tokens": int(usage[["prompt_tokens", "new_tokens"]].sum().sum()) if len(usage) else 0,
        "secondes": result["seconds"],
        "usage": result["usage"], "trace": result["trace"],
        "verdicts": [{**v, "supported": bool(v["supported"])} for v in detail.to_dict("records")],
        "pannes": detect_failures(result, item),
    }


def failed_run(system_name, item, error):
    """Exécution impossible (mémoire GPU) : comptée comme un échec du système, sans note."""
    return {
        "système": system_name, "type": item["type"], "question": item["question"], "note": "", "erreur": error,
        "précision citations": float("nan"), "couverture": 0.0, "rappel sources": 0.0, "citations": 0, "citations fausses": 0,
        "appels LLM": 0, "tokens": 0, "secondes": 0.0, "usage": [], "trace": [event(system_name, "échec", error)], "verdicts": [], "pannes": [],
    }


records = load_results()
print(f"{len(records)}/{len(SYSTEMS) * len(QUESTIONS)} exécutions relues depuis {RESULTS_PATH.name}")

# Protocole complet (4 systèmes × 10 questions, plusieurs heures) : déjà exécuté, résultats relus ci-dessus.
# Décommenter pour compléter les exécutions manquantes (la boucle reprend où elle s'était arrêtée).
# done = {(r["système"], r["question"]) for r in records}
# for system_name in SYSTEMS:
#     for item in QUESTIONS:
#         if (system_name, item["question"]) in done:
#             continue
#         start = time.time()
#         try:
#             record = evaluate_run(system_name, item)
#         except torch.cuda.OutOfMemoryError:
#             torch.cuda.empty_cache()
#             record = failed_run(system_name, item, "mémoire GPU insuffisante (contexte trop long)")
#         print(f"{len(records) + 1}/{len(SYSTEMS) * len(QUESTIONS)} | {system_name} | {item['question'][:60]}... ({time.time() - start:.0f} s)")
#         with RESULTS_PATH.open("a", encoding="utf-8") as file:
#             file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
#         records.append(record)

runs = pd.DataFrame(records)
print(f"échecs mémoire : {int(runs['erreur'].notna().sum()) if 'erreur' in runs else 0}")
METRICS = ["précision citations", "couverture", "rappel sources", "citations", "citations fausses", "appels LLM", "tokens", "secondes"]
runs.groupby("système")[METRICS].mean().round(2)

# %% [cellule 62]
# Réévaluation : une citation placée après le point (« phrase. [article:…] ») était comptée comme une phrase sans citation,
# et le juge évaluait une affirmation vide. Cellule idempotente : une fois appliquée, rien n'est recalculé. On rattache la citation à sa phrase, puis on refait le jugement des notes concernées.
CITATION_AFTER_DOT = re.compile(r"([.!?])\s*((?:\[(?:article|brevet|réf)\s*:[^\]]+\]\s*)+)")


def attach_citations(note):
    return CITATION_AFTER_DOT.sub(lambda m: " " + m.group(2).strip() + m.group(1) + " ", note).strip()


changed = 0
for r in records:
    fixed = attach_citations(r["note"])
    if fixed == r["note"] or r.get("erreur"):
        continue
    changed += 1
    precision, detail = citation_precision(fixed)
    _, uncited = note_claims(fixed)
    r.update({
        "note": fixed, "précision citations": float(precision), "citations": len(detail),
        "citations fausses": int((~detail["supported"].astype(bool)).sum()),
        "verdicts": [{**v, "supported": bool(v["supported"])} for v in detail.to_dict("records")],
        "pannes": [p for p in r["pannes"] if p["code"] != "FM-1.1"]
        + ([{"code": "FM-1.1", "catégorie": MAST["FM-1.1"], "détail": f"{len(uncited)} phrase(s) de la note sans citation"}] if uncited else []),
    })
if changed:
    RESULTS_PATH.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in records), encoding="utf-8")
runs = pd.DataFrame(records)
print(f"{changed} note(s) réévaluée(s)")
runs.groupby("système")[METRICS].mean().round(2)

# %% [cellule 65]
# Par type de question : couverture des faits et précision des citations
runs.pivot_table(index="type", columns="système", values=["couverture", "précision citations"], aggfunc="mean").round(2)

# %% [cellule 67]
# Coût par rôle (moyenne par question)
usage_rows = [{**u, "système": r["système"]} for r in records for u in r["usage"]]
cost = pd.DataFrame(usage_rows).groupby(["système", "agent"]).agg(
    appels=("seconds", "size"), tokens_lus=("prompt_tokens", "sum"), tokens_générés=("new_tokens", "sum"), secondes=("seconds", "sum")
)
(cost / len(QUESTIONS)).round(1)

# %% [cellule 69]
# Ablation du relecteur : citations fausses qui restent dans la note finale
ablation = runs[runs["système"].isin(["équipe (superviseur)", "équipe sans relecteur"])]
ablation.groupby("système")[["citations", "citations fausses", "précision citations", "couverture", "appels LLM", "secondes"]].agg(["mean", "sum"]).round(2)

# %% [cellule 71]
# Pannes repérées automatiquement, classées avec MAST (à confirmer sur les traces)
failures = pd.DataFrame([{"système": r["système"], "question": r["question"][:60], **f} for r in records for f in r["pannes"]])
if len(failures):
    display(failures.groupby(["code", "catégorie", "système"]).size().unstack(fill_value=0))
    display(failures)


# Vérification incorrecte (FM-3.3) : le relecteur a accepté la note, mais le juge trouve des citations fausses
accepted_wrong = runs[(runs["système"] == "équipe (superviseur)") & (runs["citations fausses"] > 0)
                      & runs["trace"].apply(lambda t: any(s["action"].startswith("note acceptée") for s in t))]
print(f"FM-3.3 : {len(accepted_wrong)} note(s) acceptée(s) par le relecteur malgré des citations jugées fausses")

# %% [markdown 73] ### 5.4 Trace commentée, tableaux du rapport, relecture du juge

# %% [cellule 75]
# Trace commentée d'une exécution complète : qui a fait quoi, avec quels outils -> trace_commentee.md
CHOSEN_SYSTEM, CHOSEN_QUESTION = "équipe (superviseur)", 3


def comment(step):
    agent, action = step["agent"], step["action"]
    if action == "délègue à rédacteur":
        return "Le superviseur juge les rapports suffisants : il passe la main au rédacteur."
    if action.startswith("délègue à"):
        return "Le superviseur choisit le spécialiste et lui écrit une tâche précise (sortie structurée `Delegation`)."
    if action.startswith("délégation répétée"):
        return "Garde-fou : tâche quasi identique à une déjà faite, refusée (FM-1.3 évitée)."
    if action.startswith("budget de délégations"):
        return "Garde-fou : limite de délégations atteinte, on passe au rédacteur (FM-1.5)."
    if action.startswith("décision invalide"):
        return "Sortie du superviseur non conforme au schéma : repli sur le rédacteur."
    if action.startswith("plan"):
        return "Chaîne fixe : le planificateur répartit la question entre les spécialistes, lancés en parallèle (`Send`)."
    if "appel(s) d'outils" in action:
        if action.startswith("0 "):
            return "Le spécialiste répond sans outil : risque de réponse inventée (FM-1.2)."
        return "Le spécialiste cherche dans son seul corpus, puis rend un rapport court avec citations."
    if agent == "rédacteur":
        return "Le rédacteur ne voit que la question et les rapports : chaque phrase doit citer une source d'un rapport."
    if action.startswith("note acceptée"):
        return "Le relecteur a relu les pages citées et n'a rien trouvé à corriger."
    if action.startswith("renvoie au travail"):
        return "Le relecteur a trouvé des citations non soutenues : la note repart au rédacteur (une seule fois)."
    if action.startswith("révision déjà demandée"):
        return "Garde-fou : une seule révision autorisée, la note est acceptée telle quelle."
    if action.startswith("outil"):
        return "L'agent unique appelle lui-même un outil, tous corpus confondus."
    return ""


def cell_text(text, size=300):
    return " ".join(str(text).split())[:size].replace("|", "/")


def export_trace(record, path="trace_commentee.md"):
    lines = [f"# Trace commentée : {record['système']}", "", f"**Question** : {record['question']}", "",
             "| # | Agent | Action / outils | Résultat | Commentaire |", "| --- | --- | --- | --- | --- |"]
    for i, step in enumerate(record["trace"], 1):
        lines.append(f"| {i} | {step['agent']} | {cell_text(step['action'], 400)} | {cell_text(step['detail'])} | {comment(step)} |")
    roles = pd.DataFrame(record["usage"]).groupby("agent").size().to_dict() if record["usage"] else {}
    wrong = [v for v in record["verdicts"] if not v["supported"]]
    lines += ["", "**Note finale**", "", record["note"], "",
              f"**Bilan** : {record['appels LLM']} appels au LLM {roles}, {record['tokens']} tokens, {record['secondes']:.0f} s ; "
              f"précision des citations {record['précision citations']:.2f}, couverture {record['couverture']:.2f}, "
              f"rappel des sources {record['rappel sources']:.2f}.", "",
              "**Citations jugées fausses** : " + ("; ".join(f"{v['citation']} ({cell_text(v['reason'], 150)})" for v in wrong) or "aucune"), "",
              "**Pannes repérées** : " + ("; ".join(f"{p['code']} {p['détail']}" for p in record["pannes"]) or "aucune")]
    return save_output(path, "\n".join(lines))


chosen = next(r for r in records if r["système"] == CHOSEN_SYSTEM and r["question"] == QUESTIONS[CHOSEN_QUESTION]["question"])
path = export_trace(chosen)
print(path.read_text(encoding="utf-8"))

# %% [cellule 77]
# Tableaux du rapport (sections 4 et 5.2) -> resultats_rapport.md, à recopier dans le rapport
def table(df):
    return df.round(2).to_markdown()


team_usage = pd.DataFrame([u for r in records if r["système"] == "équipe (superviseur)" for u in r["usage"]])
team_usage["rôle"] = team_usage["agent"].where(~team_usage["agent"].str.startswith("spécialiste"), "spécialistes")
sections = {
    "4.1 Comparaison des systèmes (moyennes par question)": runs.groupby("système")[METRICS].mean(),
    "4.2 Couverture par type de question": runs.pivot_table(index="type", columns="système", values="couverture", aggfunc="mean"),
    "4.3 Coût par rôle de l'équipe (moyenne par question)": team_usage.groupby("rôle").agg(
        appels=("seconds", "size"), tokens_lus=("prompt_tokens", "sum"), tokens_générés=("new_tokens", "sum"), secondes=("seconds", "sum")
    ) / len(QUESTIONS),
    "4.4 Ablation du relecteur": ablation.groupby("système")[["citations fausses", "précision citations", "appels LLM", "secondes"]].agg(["sum", "mean"]),
}
if len(failures):
    sections["5.2 Pannes par système"] = failures.groupby(["code", "système"]).size().unstack(fill_value=0)
report_md = "\n\n".join(f"### {title}\n\n{table(df)}" for title, df in sections.items())
save_output("resultats_rapport.md", report_md)
print(report_md)

# %% [cellule 79]
# Relecture humaine des verdicts du juge : échantillon de 15 citations, à vérifier à la main dans les sources
verdicts = pd.DataFrame([{"système": r["système"], **v} for r in records for v in r["verdicts"]])
verdicts.sample(min(15, len(verdicts)), random_state=0)[["système", "phrase", "citation", "supported", "reason"]]

# %% [cellule 81]
# Human check of the judge: each sampled verdict with the source passage it was judged against
sample = verdicts.sample(min(15, len(verdicts)), random_state=0)
for n, v in enumerate(sample.to_dict("records"), 1):
    kind, _, target = v["citation"].partition(":")
    source = cited_text(kind, target, v["phrase"])
    print(f"--- {n}. [{v['citation']}] juge : {'appuyée' if v['supported'] else 'NON appuyée'} ({v['reason']})")
    print(f"Phrase : {v['phrase']}")
    print(f"Source : {(source or 'introuvable')[:700]}\n")

# %% [markdown 82] # Partie 2 · J5 · Promptfoo : réévaluer trois sorties enregistrées

# %% [cellule 84]
import csv
import math
import subprocess

PROMPTFOO_DIR = OUT_DIR / "promptfoo"
PROMPTFOO_DIR.mkdir(exist_ok=True)
SOURCES = {q["question"]: q["sources"] for q in QUESTIONS}


def expected_ref(record):
    """Observable criterion: the note must cite the expected source (patent first, otherwise the first expected source)."""
    sources = SOURCES[record["question"]]
    source = next((s for s in sources if s.startswith("brevet:")), sources[0])
    return source.split(":", 1)[1].split("/")[0]


def score(record):
    precision = record["précision citations"]
    return (record["couverture"], 0.0 if precision is None or math.isnan(precision) else precision)


valid = [r for r in records if r.get("note") and not r.get("erreur")]
success, failure = max(valid, key=score), min(valid, key=score)
ambiguous = next(
    (r for r in valid if r is not success and r is not failure and expected_ref(r) in r["note"] and r["citations fausses"] > 0),
    sorted(valid, key=score)[len(valid) // 2],
)
CASES = [("réussite", success), ("échec", failure), ("ambigu", ambiguous)]

with open("cases.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["sortie", "ref", "__description"])
    for label, r in CASES:
        writer.writerow([" ".join(r["note"].split()), expected_ref(r), f"{label} | {r['système']} | {r['question'][:60]}"])

Path("promptfooconfig.yaml").write_text("""\
description: Mini-projet RAG - la note cite-t-elle la source attendue ?
prompts: ['{{sortie}}']
providers: [echo]
defaultTest:
  assert:
    - type: contains
      value: '{{ref}}'
tests: file://cases.csv
""", encoding="utf-8")

pd.DataFrame([{"cas": label, "système": r["système"], "question": r["question"][:70], "ref attendue": expected_ref(r),
               "couverture": r["couverture"], "précision (juge)": r["précision citations"],
               "citations fausses (juge)": r["citations fausses"]} for label, r in CASES])

# %% [cellule 86]
if (PROMPTFOO_DIR / "results.json").exists():
    shutil.copy(PROMPTFOO_DIR / "results.json", "results_promptfoo.json")
    print("Résultats Promptfoo relus depuis le Drive (évaluation déjà faite).")
else:
    npm, npx = shutil.which("npm"), shutil.which("npx")
    assert npm and npx, "Node.js >= 22 est requis (https://nodejs.org) pour lancer Promptfoo."
    env = {**os.environ, "PROMPTFOO_DISABLE_TELEMETRY": "1", "PROMPTFOO_DISABLE_UPDATE": "1"}
    subprocess.run([npm, "install", "--silent", "promptfoo"], check=True, env=env)
    subprocess.run([npx, "promptfoo", "eval", "-o", "results_promptfoo.json", "--no-cache"], env=env)
    for name in ["promptfooconfig.yaml", "cases.csv"]:
        shutil.copy(name, PROMPTFOO_DIR / name)
    shutil.copy("results_promptfoo.json", PROMPTFOO_DIR / "results.json")

output = json.loads(Path("results_promptfoo.json").read_text(encoding="utf-8"))
comparison = pd.DataFrame([{
    "cas": (r.get("testCase") or {}).get("description") or r["vars"].get("__description"),
    "ref": r["vars"]["ref"],
    "promptfoo (contains)": "PASS" if r["success"] else "FAIL",
    "raison": (r.get("gradingResult") or {}).get("reason", ""),
} for r in output["results"]["results"]])
comparison["précision (juge)"] = [r["précision citations"] for _, r in CASES]
comparison["citations fausses (juge)"] = [r["citations fausses"] for _, r in CASES]
comparison

# %% [cellule 88]
# Material for the human check: the judge's verdict on every citation of the three notes
for label, r in CASES:
    print(f"\n===== {label.upper()} | {r['système']} | {r['question'][:70]}")
    for v in r["verdicts"]:
        print(f"  {'✓' if v['supported'] else '✗'} [{v['citation']}] {v['phrase'][:120]}\n      juge : {v['reason'][:200]}")

# %% [cellule 90]
COMMENTS = {
    "réussite": ("Vraie réussite : les 5 citations portent sur la bonne synthèse et sur sa bibliographie (25 questions ouvertes, "
                  "référence la plus citée 8 fois), et le juge les valide toutes. Ici PASS et juge sont d'accord."),
    "échec": ("Mauvais corpus interrogé. La référence est dans la bibliographie de la synthèse multi-agent, mais le superviseur "
              "délègue au spécialiste articles, puis sa délégation répétée est refusée : le spécialiste bibliographie n'est jamais appelé. "
              "Le rédacteur, sans information, cite le nom d'un rapport ([réf:rapport_articles]) : 6 citations fausses sur 6."),
    "ambigu": ("PASS trompeur. EP0615422 est bien cité, mais la note ne couvre que la moitié des faits attendus (couverture 0.5) : "
              "la comparaison article / brevet reste incomplète. La seule citation rejetée (article, p. 6, facteurs individuels) "
              "est discutable : le juge ne voit que l'extrait de la p. 6, alors que l'article traite des sources de biais. "
              "Présence de la référence ≠ note fidèle et complète."),
}

lines = ["# Réévaluation Promptfoo : commentaire humain", "",
         "Critère observable : la note cite la source attendue (`contains`). Présence ≠ preuve de fidélité.", ""]
for (label, r), (_, row) in zip(CASES, comparison.iterrows()):
    lines += [f"## {label.capitalize()} : {r['système']}", f"- Question : {r['question']}",
              f"- Référence attendue : `{row['ref']}` → Promptfoo **{row['promptfoo (contains)']}**",
              f"- Juge LLM : précision {r['précision citations']:.2f}, {r['citations fausses']} citation(s) fausse(s)",
              f"- **Avis humain** : {COMMENTS[label]}", ""]
shutil.copy(save_output("commentaire_humain.md", "\n".join(lines)), PROMPTFOO_DIR / "commentaire_humain.md")
print("\n".join(lines))

# %% [markdown 92] # Partie 3 · J6 · Optimiser l'équipe d'agents, en full auto ou avec un humain

# %% [markdown 93] ### Configuration : LLM de l'optimiseur

# %% [cellule 95]
API_MODEL = "openrouter/qwen/qwen3-next-80b-a3b-instruct"   # any OpenRouter model id, prefixed with "openrouter/"


def find_api_key():
    """OPENROUTER_API_KEY from the environment, or from the Colab secrets. Never printed nor saved."""
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    if IN_COLAB:
        try:
            from google.colab import userdata
            return userdata.get("OPENROUTER_API_KEY")
        except Exception:   # secret missing, or notebook access not granted
            return None
    return None


_key = find_api_key()
if _key:
    os.environ["OPENROUTER_API_KEY"] = _key
OPTIMIZER_LLM = API_MODEL if _key else "Qwen local"
del _key
print(f"LLM de l'optimiseur : {OPTIMIZER_LLM}" + (" (clé OpenRouter trouvée)" if OPTIMIZER_LLM != "Qwen local" else " (aucune clé : tout reste local)"))

# %% [markdown 96] ## 00 · Baseline : performance initiale (3 fois au moins)

# %% [cellule 98]
import platform
import random
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version

SYSTEM_NAME = "équipe (superviseur)"
SPLITS = {0: "dev", 1: "dev", 2: "dev", 3: "dev", 4: "val", 6: "val", 8: "val", 5: "test", 7: "test", 9: "test"}
METRICS = ["précision citations", "couverture", "rappel sources", "citations", "citations fausses", "appels LLM", "tokens", "secondes"]
GREEDY_SEEDS = [1, 2, 3]
SAMPLED_SEEDS = [11, 12, 13]
SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.95}
_greedy_generate = globals().get("_greedy_generate", generate)


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextmanager
def agents_sampling(enabled):
    """Inside the block, every agent call samples; `generate` is greedy again afterwards (the judge always is)."""
    global generate
    if enabled:
        generate = lambda messages, **kwargs: _greedy_generate(messages, **{**SAMPLING, **kwargs})
    try:
        yield
    finally:
        generate = _greedy_generate


def score_team_result(result, item):
    precision, detail = citation_precision(result["note"])
    usage = pd.DataFrame(result["usage"])
    return {
        "note": result["note"],
        "précision citations": float(precision),
        "couverture": float(fact_coverage(result["note"], item["facts"])),
        "rappel sources": source_recall(item["sources"], result["sources"]),
        "citations": len(detail),
        "citations fausses": int((~detail["supported"].astype(bool)).sum()),
        "appels LLM": len(usage),
        "tokens": int(usage[["prompt_tokens", "new_tokens"]].sum().sum()) if len(usage) else 0,
        "secondes": result["seconds"],
        "usage": result["usage"],
        "trace": result["trace"],
        "verdicts": [{**v, "supported": bool(v["supported"])} for v in detail.to_dict("records")],
        "pannes": detect_failures(result, item),
    }


def run_baseline(path, seeds, sampled):
    """Runs the team on every question once per seed; resumes from the JSONL file on Drive."""
    records_ = read_jsonl(path)
    done = {(r["seed"], r["qid"]) for r in records_}
    for run, seed in enumerate(seeds, start=1):
        for idx, item in enumerate(QUESTIONS):
            qid = f"q{idx + 1}"
            if (seed, qid) in done:
                continue
            set_all_seeds(seed)
            start = time.time()
            try:
                with agents_sampling(sampled):
                    result = run_team(team, item["question"])
                record = score_team_result(result, item)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                record = {"note": "", "erreur": "mémoire GPU", **{m: float("nan") for m in METRICS}, "couverture": 0.0,
                          "usage": [], "trace": [], "verdicts": [], "pannes": []}
            record.update({"run": run, "seed": seed, "mode": "échantillonné" if sampled else "glouton", "qid": qid,
                           "split": SPLITS[idx], "type": item["type"], "question": item["question"]})
            append_jsonl(path, record)
            records_.append(record)
            print(f"run {run}/{len(seeds)} (graine {seed}) | {qid} ({SPLITS[idx]}) | couverture {record['couverture']:.2f} "
                  f"| précision {record['précision citations']:.2f} | {time.time() - start:.0f} s")
    print(f"{len(records_)}/{len(seeds) * len(QUESTIONS)} exécutions disponibles dans {path.name}")
    return pd.DataFrame(records_)


def summarize(df):
    """Per-run means over the questions, then mean and standard deviation across runs."""
    per_run = df.groupby("run")[METRICS].mean()
    summary = per_run.agg(["mean", "std"]).T.round(3)
    summary.columns = ["moyenne", "écart-type entre runs"]
    return per_run, summary

# %% [markdown 99] ### 00.1 Baseline gloutonne (3 exécutions)

# %% [cellule 101]
greedy_df = run_baseline(BASELINE_PATH, GREEDY_SEEDS, sampled=False)
greedy_per_run, greedy_summary = summarize(greedy_df)
greedy_summary

# %% [cellule 103]
def by_split(df):
    return df.groupby(["split", "run"])[METRICS].mean().groupby("split").agg(["mean", "std"]).round(3)


def by_question(df):
    table = df.pivot_table(index=["qid", "split", "type"], columns="run", values="couverture").round(2)
    table["écart"] = table.max(axis=1) - table.min(axis=1)
    return table


display(by_split(greedy_df)[["précision citations", "couverture", "rappel sources", "secondes"]])
by_question(greedy_df)

# %% [markdown 105] ### 00.2 Baseline échantillonnée (3 exécutions, température 0.7)

# %% [cellule 107]
sampled_df = run_baseline(SAMPLED_PATH, SAMPLED_SEEDS, sampled=True)
sampled_per_run, sampled_summary = summarize(sampled_df)
sampled_summary

# %% [cellule 109]
comparison_modes = pd.DataFrame({
    "glouton (moyenne)": greedy_per_run.mean(),
    "échantillonné (moyenne)": sampled_per_run.mean(),
    "échantillonné (écart-type)": sampled_per_run.std(),
    "échantillonné (min run)": sampled_per_run.min(),
    "échantillonné (max run)": sampled_per_run.max(),
}).round(3)
display(comparison_modes)
by_question(sampled_df)

# %% [markdown 111] ### 00.3 Mesure corrigée (v2)

# %% [cellule 113]
MEASURE_PATH = DRIVE_DIR / f"j6_mesure_v2{VARIANT_SUFFIX}.jsonl"   # judge-only cache: one line per (question, note)
JUDGED = ["précision citations", "couverture", "citations", "citations fausses"]
_JUDGED = {(r["qid"], r["note_md5"]): r for r in read_jsonl(MEASURE_PATH)}


def md5(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def fact_presence(note, facts):
    """Same judge prompt as fact_coverage, but keeps the verdict of each fact (used as feedback later)."""
    return [
        generate_structured([{"role": "user", "content": f"Note :\n{note}\n\nInformation : {fact}\n\nLa note contient-elle cette information ?"}],
                            Presence, agent="juge").present
        for fact in facts
    ]


def judge_v2(note, qid):
    """Measure v2 of one note: citations re-attached to their sentence, then judged. Cached on Drive."""
    key = (qid, md5(note))
    if key not in _JUDGED:
        facts = QUESTIONS[int(qid[1:]) - 1]["facts"]
        fixed = attach_citations(note)
        precision, detail = citation_precision(fixed)
        present = fact_presence(fixed, facts)
        row = {
            "qid": qid, "note_md5": key[1],
            "précision citations": float(precision),
            "couverture": float(np.mean(present)) if facts else float("nan"),
            "citations": len(detail),
            "citations fausses": int((~detail["supported"].astype(bool)).sum()),
            "verdicts": [{**v, "supported": bool(v["supported"])} for v in detail.to_dict("records")],
            "faits manquants": [f for f, p in zip(facts, present) if not p],
        }
        append_jsonl(MEASURE_PATH, row)
        _JUDGED[key] = row
    return _JUDGED[key]


def to_v2(df, label):
    """Same runs, measure v2. A note the fix leaves unchanged keeps its v1 scores (same judge, same input)."""
    affected = df["note"].fillna("").map(lambda n: bool(n) and attach_citations(n) != n)
    print(f"{label} : {affected.sum()}/{len(df)} notes concernées ({df.loc[affected, 'note'].nunique()} distinctes, jugées une seule fois)")
    rows = []
    for r, hit in zip(df.to_dict("records"), affected):
        if hit:
            r = {**r, **{m: judge_v2(r["note"], r["qid"])[m] for m in JUDGED}}
        rows.append(r)
    return pd.DataFrame(rows)


greedy_v2 = to_v2(greedy_df, "glouton")
sampled_v2 = to_v2(sampled_df, "échantillonné")
greedy_per_run_v2, greedy_summary_v2 = summarize(greedy_v2)
sampled_per_run_v2, sampled_summary_v2 = summarize(sampled_v2)
comparison_measures = pd.DataFrame({
    "glouton v1": greedy_per_run.mean(),
    "glouton v2": greedy_per_run_v2.mean(),
    "échantillonné v1": sampled_per_run.mean(),
    "échantillonné v2": sampled_per_run_v2.mean(),
    "échantillonné v2 (écart-type)": sampled_per_run_v2.std(),
}).loc[JUDGED].round(3)
comparison_measures

# %% [cellule 115]
# Reference for the next steps: greedy baseline, measure v2, per split (val = selection, test = final check)
by_split(greedy_v2)

# %% [markdown 117] ### 00.4 `results.json` de la baseline

# %% [cellule 119]
def gpu_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def baseline_block(per_run, summary, df):
    return {
        "summary": summary.to_dict("index"),
        "per_run": per_run.round(4).reset_index().to_dict("records"),
        "per_split": {s: {m: {"mean": float(v[(m, "mean")]), "std": float(v[(m, "std")])} for m in METRICS}
                      for s, v in by_split(df).iterrows()},
        "records": df[["run", "seed", "qid", "split", "type"] + METRICS].round(4).to_dict("records"),
    }


CONFIG = {
    "stage": "00-baseline",
    "system": SYSTEM_NAME,
    "decoding": {
        "greedy": {"seeds": GREEDY_SEEDS, "agents": "do_sample=False", "note": "sampling T=0.7 only on generate_structured retries"},
        "sampled": {"seeds": SAMPLED_SEEDS, "agents": SAMPLING, "judge": "greedy"},
    },
    "models": {"llm": MODEL_NAME, "llm_variant": MODEL_VARIANT, "embedder": "google/embeddinggemma-2",
               "reranker": "Qwen/Qwen3-Reranker-0.6B", "judge": MODEL_NAME},
    "budgets": {"MAX_SPECIALIST_STEPS": MAX_SPECIALIST_STEPS, "MAX_DELEGATIONS": MAX_DELEGATIONS, "MAX_REVISIONS": MAX_REVISIONS,
                "MAX_CHECKS": MAX_CHECKS, "MAX_TOOL_CHARS": MAX_TOOL_CHARS, "MAX_CALLS_PER_STEP": MAX_CALLS_PER_STEP},
    "measure": {
        "v1": "partie 1 telle qu'exécutée : une citation placée après le point est jugée sur une affirmation vide",
        "v2": "citations rattachées à leur phrase (attach_citations) avant le jugement ; même juge, agent inchangé",
        "reference": "v2",
        "cache": str(MEASURE_PATH),
    },
    "transmission": TRANSMISSION,
    "prompts": {
        "supervisor": SUPERVISOR_SYSTEM,
        "writer": WRITER_SYSTEM,
        "specialists": {key: specialist_system(key) for key in ROLES},
        "citation_rules": CITATION_RULES,
        "note_rules": NOTE_RULES,
    },
    "questions": [{"qid": f"q{i + 1}", "split": SPLITS[i], "type": q["type"], "question": q["question"],
                   "sources": q["sources"], "facts": q["facts"]} for i, q in enumerate(QUESTIONS)],
    "metrics": METRICS,
    "storage": {"greedy": str(BASELINE_PATH), "sampled": str(SAMPLED_PATH), "cache": str(CACHE_DIR)},
    "environment": {"gpu": gpu_name(), "vram_gb": round(VRAM_GB, 1), "python": platform.python_version(),
                    "versions": {p: version(p) for p in ["torch", "transformers", "sentence-transformers", "langgraph", "chromadb"]}},
}

results = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "config": CONFIG,
    "baseline_greedy": baseline_block(greedy_per_run, greedy_summary, greedy_df),
    "baseline_sampled": baseline_block(sampled_per_run, sampled_summary, sampled_df) if len(sampled_df) else None,
    "baseline_greedy_v2": baseline_block(greedy_per_run_v2, greedy_summary_v2, greedy_v2),
    "baseline_sampled_v2": baseline_block(sampled_per_run_v2, sampled_summary_v2, sampled_v2) if len(sampled_v2) else None,
}
path = save_output("results.json", json.dumps(results, ensure_ascii=False, indent=2, default=str))
print(f"results.json enregistré ({path}) : {len(greedy_df)} exécutions gloutonnes, {len(sampled_df)} échantillonnées")

# %% [markdown 120] ## 01 · Rendre le code optimisable (modifications minimales et génériques)

# %% [markdown 121] ### 01.1 Registre des composants

# %% [cellule 123]
import inspect
import threading
from dataclasses import dataclass
from typing import Callable

from transformers.utils import get_json_schema

_base_specialist_system = globals().get("_base_specialist_system", specialist_system)
SPECIALIST_OVERRIDES = {}


def specialist_system(key):
    """Part A prompt unless a candidate overrides it (no override = identical behaviour)."""
    return SPECIALIST_OVERRIDES.get(key) or _base_specialist_system(key)


@dataclass
class Component:
    name: str
    kind: str                     # "prompt" | "tool_doc" | "variable" | "code"
    description: str              # role of the component, shown to the optimizer and in the UI
    constraint: str               # what a valid value must respect
    get: Callable[[], str]
    set: Callable[[str], None]
    check: Callable[[str], None]  # raises ValueError on an unusable value (checked before any run)


CITATION_FORMATS = ("[article:", "[brevet:", "[réf:")


def text_check(max_chars, must_contain=()):
    def check(value):
        if not isinstance(value, str) or not value.strip() or len(value) > max_chars:
            raise ValueError(f"texte vide ou trop long (> {max_chars} caractères)")
        missing = [m for m in must_contain if m not in value]
        if missing:
            raise ValueError(f"le texte doit garder les formats de citation {missing}")
    return check


def text_constraint(max_chars, must_contain=()):
    return f"Texte en français, {max_chars} caractères au plus" + (f", qui garde les formats de citation {list(must_contain)}" if must_contain else "")


def global_prompt(var, description, must_contain=()):
    return Component(var, "prompt", description, text_constraint(4000, must_contain),
                     lambda: globals()[var], lambda v: globals().__setitem__(var, v), text_check(4000, must_contain))


def specialist_prompt(key):
    return Component(f"SPECIALIST_{key.upper()}", "prompt",
                     f"Prompt système du spécialiste {key} ({ROLES[key][2]}) : cherche avec ses outils et rend un rapport cité",
                     text_constraint(4000, CITATION_FORMATS), lambda: specialist_system(key),
                     lambda v: SPECIALIST_OVERRIDES.__setitem__(key, v), text_check(4000, CITATION_FORMATS))


ARGS_SECTION = re.compile(r"\n\s*\n\s*Args:")


def tool_doc(fn):
    """Only the description part of the docstring: the Args section (parsed into the tool schema) is kept as is."""
    def split():
        match = ARGS_SECTION.search(fn.__doc__)
        return (fn.__doc__[:match.start()], fn.__doc__[match.start():]) if match else (fn.__doc__, "")

    def check(value):
        text_check(600)(value)
        if "Args:" in value:
            raise ValueError("ne réécrire que la description, pas la section Args")

    def set_(value):
        fn.__doc__ = value.strip() + split()[1]

    return Component(f"DOC_{fn.__name__}", "tool_doc", f"Description de l'outil {fn.__name__} : la seule chose que le modèle voit de l'outil",
                     "Une ou deux phrases, 600 caractères au plus, sans section Args", lambda: split()[0].strip(), set_, check)


def global_int(var, low, high, description):
    def check(value):
        if not str(value).strip().isdigit() or not low <= int(value) <= high:
            raise ValueError(f"entier entre {low} et {high} attendu")
    return Component(var, "variable", description, f"Entier entre {low} et {high}",
                     lambda: str(globals()[var]), lambda v: globals().__setitem__(var, int(v)), check)


FORBIDDEN_CODE = re.compile(r"\b(import|open|exec|eval|globals|locals|getattr|setattr|delattr|os|sys|shutil|subprocess)\b|__")
_ORIGINAL_FUNCTIONS = globals().get("_ORIGINAL_FUNCTIONS", {})


def global_function(fn_name, description, probe):
    """Whole function as source code. A candidate is compiled in a copy of the notebook namespace, never with imports."""
    original = _ORIGINAL_FUNCTIONS.setdefault(fn_name, globals()[fn_name])
    source = inspect.getsource(original)

    def build(code):
        namespace = dict(globals())
        exec(compile(code, f"<candidat {fn_name}>", "exec"), namespace)
        if not callable(namespace.get(fn_name)):
            raise ValueError(f"le code doit définir {fn_name}")
        return namespace[fn_name]

    def check(code):
        if code == source:
            return
        if not isinstance(code, str) or FORBIDDEN_CODE.search(code):
            raise ValueError("code refusé : import, accès système ou noms en __ interdits")
        try:
            result = build(code)(probe)
        except Exception as error:
            raise ValueError(f"le code ne s'exécute pas : {error!r}") from None
        if not isinstance(result, str):
            raise ValueError(f"{fn_name} doit renvoyer une chaîne")

    def set_(code):
        globals()[fn_name] = original if code == source else build(code)

    return Component(fn_name, "code", description, f"Code Python qui définit {fn_name}(text) -> str, sans import", lambda: source, set_, check)


COMPONENTS = {c.name: c for c in [
    global_prompt("SUPERVISOR_SYSTEM", "Prompt système du superviseur : à chaque tour, délègue une sous-question à un spécialiste, ou passe au rédacteur"),
    *[specialist_prompt(key) for key in ROLES],
    global_prompt("WRITER_SYSTEM", "Prompt système du rédacteur : écrit la note, chaque phrase citée, à partir des seuls rapports", CITATION_FORMATS),
    global_prompt("BUDGET_MESSAGE", "Message qui force un agent à conclure quand son budget d'outils est épuisé"),
    *[tool_doc(fn) for fn in ALL_TOOLS.values()],
    global_int("MAX_SPECIALIST_STEPS", 1, 8, "Tours d'outils d'un spécialiste avant la réponse forcée"),
    global_int("MAX_DELEGATIONS", 1, 10, "Délégations du superviseur avant le passage forcé au rédacteur"),
    global_int("MAX_REVISIONS", 0, 3, "Renvois possibles du relecteur"),
    global_int("MAX_CHECKS", 0, 12, "Citations vérifiées par le relecteur"),
    global_function("normalize_citations", "Post-traitement des réponses des spécialistes et du rédacteur : remet les citations au format attendu",
                    probe="Le capteur mesure la pression [EP0615422, description]. Il est implanté. [article:Blood_Pressure, p. 2]"),
]}
SEED_CANDIDATE = {name: c.get() for name, c in COMPONENTS.items()}   # part 1, as measured by the baseline
_RUN_LOCK = threading.RLock()   # the agent reads notebook globals: one candidate at a time, even if an optimizer uses threads


def check_candidate(candidate):
    unknown = sorted(set(candidate) - set(COMPONENTS))
    if unknown:
        raise ValueError(f"composants inconnus : {unknown}")
    for name, value in candidate.items():
        try:
            COMPONENTS[name].check(value)
        except ValueError as error:
            raise ValueError(f"{name} : {error}") from None


@contextmanager
def apply_candidate(candidate):
    """Installs a (partial) candidate for the duration of the block, then restores part 1's components."""
    check_candidate(candidate)
    with _RUN_LOCK:
        try:
            for name, value in candidate.items():
                COMPONENTS[name].set(value)
            yield
        finally:
            for name in candidate:
                COMPONENTS[name].set(SEED_CANDIDATE[name])


pd.DataFrame([{"composant": c.name, "type": c.kind, "caractères": len(SEED_CANDIDATE[c.name]), "rôle": c.description}
              for c in COMPONENTS.values()])

# %% [markdown 124] ### 01.2 Évaluer une version : exécution, score, feedback

# %% [cellule 126]
EVALS_PATH = DRIVE_DIR / f"j6_evals{VARIANT_SUFFIX}.jsonl"              # one line per (candidate, question, mode, seed)
CANDIDATES_PATH = DRIVE_DIR / f"j6_candidates{VARIANT_SUFFIX}.jsonl"    # text of every candidate (diff with part 1)
HUMAN_PATH = DRIVE_DIR / f"j6_feedback_humain{VARIANT_SUFFIX}.jsonl"    # human feedback (step 02)
_EVALS = {(r["candidat"], r["qid"], r["mode"], r["seed"]): r for r in read_jsonl(EVALS_PATH)}
_CANDIDATES = {r["candidat"] for r in read_jsonl(CANDIDATES_PATH)}
HUMAN_FEEDBACK = {(r["candidat"], r["qid"]): r["feedback"] for r in read_jsonl(HUMAN_PATH)}
LAST_RECORD = {}   # last record per question, read by the OpenTrace guide
QIDS = {f"q{i + 1}": i for i in range(len(QUESTIONS))}
SPLIT_QIDS = {s: [q for q, i in QIDS.items() if SPLITS[i] == s] for s in ("dev", "val", "test")}
EVAL_SETTINGS = {"scorer": "équilibré", "feedback": "juge", "mode": "glouton", "seed": GREEDY_SEEDS[0]}   # set by the UI (step 02)


def candidate_id(candidate):
    """Stable id of the full candidate: a partial candidate is completed with part 1's components."""
    full = {**SEED_CANDIDATE, **candidate}
    cid = md5(json.dumps(full, sort_keys=True, ensure_ascii=False))[:12]
    if cid not in _CANDIDATES:
        append_jsonl(CANDIDATES_PATH, {"candidat": cid, "diff": {k: v for k, v in full.items() if v != SEED_CANDIDATE.get(k)}})
        _CANDIDATES.add(cid)
    return cid


def failed(message):
    return {"note": "", "erreur": message, **{m: 0.0 for m in METRICS},
            "verdicts": [], "faits manquants": [], "sources manquantes": [], "pannes": [], "trace": []}


def evaluate_once(candidate, qid, mode, seed):
    item = QUESTIONS[QIDS[qid]]
    try:
        check_candidate(candidate)
    except ValueError as error:
        return failed(f"candidat invalide : {error}")
    set_all_seeds(seed)
    try:
        with apply_candidate(candidate), agents_sampling(mode == "échantillonné"):
            result = run_team(team, item["question"])
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return failed("mémoire GPU")
    except Exception as error:
        return failed(f"exécution interrompue : {error!r}"[:500])
    judged = judge_v2(result["note"], qid)
    usage = pd.DataFrame(result["usage"])
    return {
        "note": result["note"],
        **{m: judged[m] for m in JUDGED},
        "rappel sources": source_recall(item["sources"], result["sources"]),
        "appels LLM": len(usage),
        "tokens": int(usage[["prompt_tokens", "new_tokens"]].sum().sum()) if len(usage) else 0,
        "secondes": result["seconds"],
        "verdicts": judged["verdicts"],
        "faits manquants": judged["faits manquants"],
        "sources manquantes": [s for s in item["sources"] if source_recall([s], result["sources"]) == 0],
        "pannes": detect_failures({**result, "note": attach_citations(result["note"])}, item),
        "trace": result["trace"],
    }


def run_candidate(candidate, qid, mode=None, seed=None):
    """Team run + measure v2 on one question. Stored on Drive: a (candidate, question, mode, seed) never runs twice."""
    mode = mode or EVAL_SETTINGS["mode"]
    seed = EVAL_SETTINGS["seed"] if seed is None else seed
    with _RUN_LOCK:
        cid = candidate_id(candidate)
        key = (cid, qid, mode, seed)
        record = _EVALS.get(key)
        if record is None:
            start = time.time()
            record = {**evaluate_once(candidate, qid, mode, seed), "candidat": cid, "qid": qid, "mode": mode, "seed": seed, "split": SPLITS[QIDS[qid]]}
            if record.get("erreur") != "mémoire GPU":   # transient: retried next time
                append_jsonl(EVALS_PATH, record)
                _EVALS[key] = record
            print(f"candidat {cid} | {qid} | couverture {record['couverture']:.2f} | précision {record['précision citations']:.2f} "
                  f"| {time.time() - start:.0f} s" + (f" | {record['erreur']}" if record.get("erreur") else ""))
        LAST_RECORD[qid] = record
        return record


def evaluate_candidate(candidate, qids, mode=None, seed=None):
    return pd.DataFrame([run_candidate(candidate, qid, mode, seed) for qid in qids])


# --- Scoring methods: computed from a stored record, never from a new run
BASE_TOKENS = float(greedy_df["tokens"].mean())
SCORERS = {
    "couverture": lambda r: r["couverture"],
    "précision": lambda r: r["précision citations"],
    "équilibré": lambda r: (r["couverture"] + r["précision citations"]) / 2,
    "équilibré, pénalité coût": lambda r: (r["couverture"] + r["précision citations"]) / 2 - 0.1 * max(0.0, r["tokens"] / BASE_TOKENS - 1),
}


def score_of(record, scorer=None):
    value = SCORERS[scorer or EVAL_SETTINGS["scorer"]](record)
    return 0.0 if record.get("erreur") or pd.isna(value) else float(value)


# --- Feedback methods: text given to the optimizer (OpenTrace feedback)
def feedback_scores(r):
    if r.get("erreur"):
        return f"Échec : {r['erreur']}"
    return (f"Couverture des faits {r['couverture']:.2f}, précision des citations {r['précision citations']:.2f} "
            f"({r['citations fausses']} fausses sur {r['citations']}), rappel des sources {r['rappel sources']:.2f}, "
            f"{r['appels LLM']} appels au LLM, {r['secondes']:.0f} s.")


def feedback_judge(r):
    lines = [feedback_scores(r)]
    if r.get("faits manquants"):
        lines.append("Faits attendus absents de la note : " + " ; ".join(r["faits manquants"]))
    if r.get("sources manquantes"):
        lines.append("Sources attendues jamais consultées : " + ", ".join(r["sources manquantes"]))
    rejected = [v for v in r.get("verdicts", []) if not v["supported"]][:5]
    lines += [f"Citation rejetée par le juge : « {v['phrase'][:150]} » [{v['citation']}] : {v['reason']}" for v in rejected]
    return "\n".join(lines)


def feedback_trace(r):
    lines = [feedback_judge(r)]
    lines += [f"Panne {p['code']} ({p['catégorie']}) : {p['détail']}" for p in r.get("pannes", [])]
    lines += ["Déroulé :"] + [f"- {s['agent']} : {s['action'][:160]}" for s in r.get("trace", [])[:15]]
    return "\n".join(lines)


FEEDBACKS = {"scores": feedback_scores, "juge": feedback_judge, "juge + trace": feedback_trace}


def feedback_for(record, method=None):
    text = FEEDBACKS[method or EVAL_SETTINGS["feedback"]](record)
    human = HUMAN_FEEDBACK.get((record["candidat"], record["qid"]))
    return text + (f"\nRetour humain : {human}" if human else "")


def add_human_feedback(candidate, qid, text):
    """Hook for step 02: a human comment, stored on Drive and appended to the automatic feedback."""
    cid = candidate_id(candidate)
    HUMAN_FEEDBACK[(cid, qid)] = text
    append_jsonl(HUMAN_PATH, {"candidat": cid, "qid": qid, "feedback": text})

# %% [markdown 127] ### 01.3 Adaptateur OpenTrace

# %% [cellule 129]
%pip install -q "trace-opt @ git+https://github.com/AgentOpt/OpenTrace.git@49d72cb2ed87e16c8302c43a01ef3b85161ab093"

# %% [cellule 130]
def targets_background(targets):
    """Role and constraint of each target, given to OptoPrime as part of its objective."""
    return "\n".join(f"- {n} ({COMPONENTS[n].kind}) : {COMPONENTS[n].description}. Contrainte : {COMPONENTS[n].constraint}." for n in targets)


# --- OpenTrace: trainable nodes, the team run as one traced operation, and a guide built on the same score and feedback
from opto import trace

try:
    from opto.trainer.guide import Guide
except ImportError:  # name used by the current OpenTrace release
    from opto.trainer.guide import AutoGuide as Guide


@trace.bundle()
def run_team_traced(qid, targets, *components):
    """Runs the multi-agent team (supervisor, 3 specialists, writer, reviewer) on question qid, with each target component
    replaced by the given value, and returns the final cited note."""
    return run_candidate(dict(zip(targets, components)), qid)["note"]


class TeamGuide(Guide):
    def __init__(self, scorer=None, feedback=None):
        super().__init__()
        self.scorer, self.feedback = scorer, feedback

    def get_feedback(self, query, response, reference=None, **kwargs):
        record = LAST_RECORD[query]
        return score_of(record, self.scorer), feedback_for(record, self.feedback)


def opentrace_problem(targets, scorer=None, feedback=None):
    """Trainable nodes (one per target), forward(qid) -> traced note, guide -> (score, feedback)."""
    params = [trace.node(SEED_CANDIDATE[n], name=n, trainable=True, description=COMPONENTS[n].description,
                         constraint=COMPONENTS[n].constraint) for n in targets]
    return params, (lambda qid: run_team_traced(qid, list(targets), *params)), TeamGuide(scorer, feedback)

# %% [markdown 131] ### 01.4 Vérifications

# %% [cellule 133]
def snapshot():
    return {
        "superviseur": SUPERVISOR_SYSTEM, "spécialiste brevets": specialist_system("brevets"),
        "outil search_patents": get_json_schema(search_patents)["function"],
        "MAX_DELEGATIONS": MAX_DELEGATIONS, "normalize_citations": normalize_citations,
    }


before = snapshot()
probe = {
    "SUPERVISOR_SYSTEM": SEED_CANDIDATE["SUPERVISOR_SYSTEM"] + " Test.",
    "SPECIALIST_BREVETS": SEED_CANDIDATE["SPECIALIST_BREVETS"] + " Test.",
    "DOC_search_patents": "Recherche dans les brevets (test).",
    "MAX_DELEGATIONS": "3",
    "normalize_citations": "def normalize_citations(text):\n    return text.upper()\n",
}
with apply_candidate(probe):
    schema = get_json_schema(search_patents)["function"]
    assert SUPERVISOR_SYSTEM.endswith(" Test.") and specialist_system("brevets").endswith(" Test.")
    assert schema["description"] == "Recherche dans les brevets (test)." and set(schema["parameters"]["properties"]) == {"query", "patent"}
    assert MAX_DELEGATIONS == 3 and normalize_citations("ab") == "AB"
assert snapshot() == before
print("1. Installation et restauration : OK pour les", len({COMPONENTS[n].kind for n in probe}), "types de composants")

print("2. Candidats invalides :")
for bad in ({"MAX_DELEGATIONS": "beaucoup"},
            {"WRITER_SYSTEM": "Écris une note."},
            {"DOC_read_claims": "Lit les revendications.\n\nArgs:\n    patent: numéro"},
            {"normalize_citations": "import os\ndef normalize_citations(text):\n    return text\n"},
            {"INCONNU": "x"}):
    try:
        check_candidate(bad)
        print("   ACCEPTÉ (anormal) :", bad)
    except ValueError as error:
        print("   refusé :", error)

# %% [cellule 135]
seed_q1 = run_candidate({}, "q1", "glouton", GREEDY_SEEDS[0])
baseline_q1 = greedy_df[(greedy_df["seed"] == GREEDY_SEEDS[0]) & (greedy_df["qid"] == "q1")].iloc[0]
print("3. Note identique à la baseline (graine 1, q1) :", seed_q1["note"] == baseline_q1["note"])
print(f"   score ({EVAL_SETTINGS['scorer']}) : {score_of(seed_q1):.2f}\n")
print(feedback_for(seed_q1, "juge + trace"))

# %% [cellule 137]
params, forward, guide = opentrace_problem(["SUPERVISOR_SYSTEM", "MAX_DELEGATIONS"])
traced_note = forward("q1")   # same candidate as the seed: read from Drive, not re-run
print("4. OpenTrace : paramètres reliés à la sortie :", sorted(p.py_name for p in traced_note.parameter_dependencies))
print("   guide :", guide.get_feedback("q1", traced_note.data)[0])

# %% [markdown 139] ## 02 · Interface d'optimisation (dérivée de Trace-Bench)

# %% [cellule 141]
%pip install -q gradio==6.33.0

# %% [markdown 142] ### 02.1 Moteur

# %% [cellule 144]
import traceback
from dataclasses import asdict, field
from types import SimpleNamespace

from opto.optimizers import OptoPrime
from opto.utils.llm import LLM, AbstractModel

RUNS_DIR = DRIVE_DIR / "j6_runs"
RUNS_DIR.mkdir(exist_ok=True)


# --- Feedback, built from blocks (requirement 3): the presets of step 01, plus a diagnosis written by the LLM
def critique_block(r):
    """New feedback method: the local LLM turns the judge's verdicts into one actionable diagnosis."""
    if r.get("erreur"):
        return []
    key = (r["candidat"], r["qid"])
    if key not in _CRITIQUES:
        evidence = "\n".join(line for b in ("scores", "faits manquants", "citations rejetées", "pannes (MAST)") for line in FEEDBACK_BLOCKS[b](r))
        _CRITIQUES[key] = generate([{"role": "user", "content": (
            "Voici l'évaluation d'une note de synthèse écrite par une équipe d'agents (superviseur, spécialistes, rédacteur, relecteur) :\n"
            f"{evidence}\n\nEn deux phrases : quelle est la cause principale des erreurs, et que faut-il changer dans les consignes des agents ?"
        )}], max_new_tokens=160, agent="critique")
    return [f"Diagnostic : {_CRITIQUES[key]}"]


_CRITIQUES = {}
FEEDBACK_BLOCKS = {
    "scores": lambda r: [feedback_scores(r)],
    "faits manquants": lambda r: ["Faits attendus absents de la note : " + " ; ".join(r["faits manquants"])] if r.get("faits manquants") else [],
    "sources manquantes": lambda r: ["Sources attendues jamais consultées : " + ", ".join(r["sources manquantes"])] if r.get("sources manquantes") else [],
    "citations rejetées": lambda r: [f"Citation rejetée par le juge : « {v['phrase'][:150]} » [{v['citation']}] : {v['reason']}"
                                     for v in [v for v in r.get("verdicts", []) if not v["supported"]][:5]],
    "pannes (MAST)": lambda r: [f"Panne {p['code']} ({p['catégorie']}) : {p['détail']}" for p in r.get("pannes", [])],
    "déroulé": lambda r: ["Déroulé :"] + [f"- {s['agent']} : {s['action'][:160]}" for s in r.get("trace", [])[:15]] if r.get("trace") else [],
    "diagnostic (LLM)": critique_block,
}
FEEDBACK_PRESETS = {
    "scores": ["scores"],
    "juge": ["scores", "faits manquants", "sources manquantes", "citations rejetées"],
    "juge + trace": ["scores", "faits manquants", "sources manquantes", "citations rejetées", "pannes (MAST)", "déroulé"],
    "juge + diagnostic": ["scores", "faits manquants", "citations rejetées", "diagnostic (LLM)"],
}


def build_feedback(record, blocks, instruction=""):
    lines = [line for b in blocks for line in FEEDBACK_BLOCKS[b](record)]
    if instruction.strip():
        lines.append(f"Consigne de l'évaluateur : {instruction.strip()}")
    return "\n".join(lines)


# --- Configuration of a run: everything the UI sets, saved as config.json
HUMAN_FEEDBACK_POLICIES = ["jamais", "au début puis auto", "toujours", "si score bas"]
HUMAN_SELECTION_POLICIES = ["jamais", "à chaque pas", "à la fin"]
AUTO_ACCEPT_POLICIES = ["si meilleur sur val", "toujours (exploration)"]


@dataclass
class OptimConfig:
    name: str = "run"
    targets: list = field(default_factory=lambda: ["SUPERVISOR_SYSTEM", "WRITER_SYSTEM"])
    scorer: str = "équilibré"
    feedback_blocks: list = field(default_factory=lambda: list(FEEDBACK_PRESETS["juge"]))
    feedback_instruction: str = ""
    human_feedback: str = "jamais"
    human_feedback_steps: int = 2          # "au début puis auto": first steps with human feedback
    human_feedback_threshold: float = 0.5  # "si score bas": human feedback when the training score is below
    human_selection: str = "jamais"
    selection_top_k: int = 3               # "à la fin": candidates shown to the human
    auto_accept: str = "si meilleur sur val"
    train_qids: list = field(default_factory=lambda: list(SPLIT_QIDS["dev"]))
    val_qids: list = field(default_factory=lambda: list(SPLIT_QIDS["val"]))
    steps: int = 4
    memory_size: int = 0                   # past feedback shown to OptoPrime
    optimizer_llm: str = OPTIMIZER_LLM     # API model if a key was found (configuration cell), otherwise "Qwen local"
    optimizer_max_tokens: int = 4096       # room for the JSON of several rewritten prompts (1500 truncated it in the first runs)
    measure_test: bool = False
    loop_version: int = 3                  # 3: code without import, invalid or answer-copying proposals refused before val

    def validate(self):
        errors = [f"cible inconnue : {t}" for t in self.targets if t not in COMPONENTS]
        errors += [f"bloc de feedback inconnu : {b}" for b in self.feedback_blocks if b not in FEEDBACK_BLOCKS]
        errors += [f"question inconnue : {q}" for q in self.train_qids + self.val_qids if q not in QIDS]
        if not self.targets: errors.append("au moins une cible")
        if not self.train_qids or not self.val_qids: errors.append("au moins une question d'entraînement et une de validation")
        if set(self.train_qids) & set(SPLIT_QIDS["test"]) or set(self.val_qids) & set(SPLIT_QIDS["test"]):
            errors.append("les questions de test ne servent qu'à la mesure finale")
        if self.scorer not in SCORERS: errors.append(f"scoring inconnu : {self.scorer}")
        if self.human_feedback not in HUMAN_FEEDBACK_POLICIES: errors.append(f"politique de feedback inconnue : {self.human_feedback}")
        if self.human_selection not in HUMAN_SELECTION_POLICIES: errors.append(f"politique de sélection inconnue : {self.human_selection}")
        if self.auto_accept not in AUTO_ACCEPT_POLICIES: errors.append(f"acceptation inconnue : {self.auto_accept}")
        if errors:
            raise ValueError(" ; ".join(errors))
        return self


def needs_human_feedback(cfg, step, train_score):
    return {"jamais": False, "toujours": True,
            "au début puis auto": step <= cfg.human_feedback_steps,
            "si score bas": train_score < cfg.human_feedback_threshold}[cfg.human_feedback]


# --- Optimizer LLM: the notebook's Qwen (no key, deterministic) or any LiteLLM model
class LocalQwen(AbstractModel):
    """OptoPrime backend on the notebook's model, greedy and without thinking."""

    def __init__(self, max_new_tokens=1500):
        self.max_new_tokens, self.last_text = max_new_tokens, ""
        super().__init__(lambda: self._complete)

    def _complete(self, messages, max_tokens=None, **kwargs):
        text = generate(messages, max_new_tokens=min(max_tokens or self.max_new_tokens, self.max_new_tokens), agent="optimiseur")
        self.last_text = text
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


class TrackedLLM(AbstractModel):
    """LiteLLM model (e.g. through OpenRouter) whose token usage is recorded in USAGE, like the local calls."""

    def __init__(self, name):
        self.inner, self.last_text = LLM(backend="LiteLLM", model=name), ""
        super().__init__(lambda: self._complete)

    def _complete(self, *args, **kwargs):
        start = time.time()
        response = self.inner(*args, **kwargs)
        self.last_text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        USAGE.append({"agent": "optimiseur", "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                      "new_tokens": getattr(usage, "completion_tokens", 0) or 0, "seconds": time.time() - start})
        return response


def make_llm(name, max_tokens=4096):
    return LocalQwen(max_tokens) if name == "Qwen local" else TrackedLLM(name)


# --- Human in the loop: the optimization thread waits on a request until the UI answers it
class HumanGate:
    def __init__(self):
        self.pending, self._answer, self._counter = None, None, 0
        self._answered = threading.Event()
        self.stop = threading.Event()

    def ask(self, kind, **payload):
        self._counter += 1
        self._answered.clear()
        self.pending = {"id": self._counter, "kind": kind, **payload}
        while not self._answered.wait(1):
            if self.stop.is_set():
                self.pending = None
                raise InterruptedError("arrêt demandé")
        self.pending = None
        return self._answer

    def answer(self, value):
        if self.pending is not None:
            self._answer = value
            self._answered.set()


# --- The optimization loop
def val_eval(candidate, cfg, gate):
    rows = []
    for qid in cfg.val_qids:
        if gate.stop.is_set():
            raise InterruptedError("arrêt demandé")
        rows.append(run_candidate(candidate, qid))
    return float(np.mean([score_of(r, cfg.scorer) for r in rows])), {r["qid"]: round(score_of(r, cfg.scorer), 3) for r in rows}


def changed_targets(candidate):
    return [n for n, v in candidate.items() if v != SEED_CANDIDATE[n]]


IMPORT_RE_LINE = re.compile(r"^[ \t]*import re[ \t]*\n?", re.MULTILINE)
ANSWER_TERM = re.compile(r"\b(?:[A-Z][\w-]{2,}|\d{4})\b")


def clean_value(name, value):
    """`re` is already in the namespace of a code component: the line `import re` the optimizer adds anyway is removed."""
    return IMPORT_RE_LINE.sub("", value) if COMPONENTS[name].kind == "code" else value


def copied_answer(record, before, proposal):
    """Names, acronyms and years of the expected answer that a proposal adds to the instructions (overfitting on the training question)."""
    terms = {t for fact in record.get("faits manquants", []) for t in ANSWER_TERM.findall(fact)}
    added = " ".join(v for n, v in proposal.items() if v != before[n])
    old = " ".join(before.values())
    return sorted(t for t in terms if t in added and t not in old)


def run_optimization(cfg, gate, log=print):
    """Runs one optimization; every step is appended to j6_runs/<run>/events.jsonl. Returns the summary."""
    cfg.validate()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + re.sub(r"\W+", "_", cfg.name)[:30]
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")

    def event(**e):
        e = {"run": run_id, "time": datetime.now(timezone.utc).isoformat(), **e}
        append_jsonl(run_dir / "events.jsonl", e)
        log(" | ".join(f"{k}={v}" for k, v in e.items() if k not in ("run", "time", "valeurs", "feedback", "val_par_question")))
        return e

    code_note = " Le module re est déjà disponible : n'écris aucun import."
    params = [trace.node(SEED_CANDIDATE[n], name=n, trainable=True, description=COMPONENTS[n].description,
                         constraint=COMPONENTS[n].constraint + (code_note if COMPONENTS[n].kind == "code" else "")) for n in cfg.targets]
    names = {id(p): n for p, n in zip(params, cfg.targets)}
    objective = (OptoPrime.default_objective + " Les variables sont des composants d'une équipe d'agents de veille scientifique "
                 "qui écrit une note de synthèse citée. Garde le français et respecte les contraintes :\n" + targets_background(cfg.targets)
                 + "\nLes consignes doivent valoir pour toutes les questions : n'y recopie jamais un titre, un auteur, une date "
                   "ou un fait propre à la question d'entraînement." + (code_note if any(COMPONENTS[n].kind == "code" for n in cfg.targets) else ""))
    llm = make_llm(cfg.optimizer_llm, cfg.optimizer_max_tokens)
    opt = OptoPrime(params, llm=llm, objective=objective, memory_size=cfg.memory_size)
    current = lambda: {names[id(p)]: p.data for p in params}

    seed = current()
    log(f"Évaluation du point de départ sur {cfg.val_qids} (≈ 4 min par question jamais évaluée)…")
    seed_val, seed_per_q = val_eval(seed, cfg, gate)
    candidates = [{"pas": 0, "candidat": candidate_id(seed), "valeurs": seed, "val": seed_val, "val_par_question": seed_per_q, "décision": "départ"}]
    best = candidates[0]
    event(type="départ", candidat=best["candidat"], val=round(seed_val, 3), val_par_question=seed_per_q)
    human_interventions = 0

    for step in range(1, cfg.steps + 1):
        if gate.stop.is_set():
            break
        qid = cfg.train_qids[(step - 1) % len(cfg.train_qids)]
        before = current()
        log(f"Pas {step}/{cfg.steps} : l'équipe répond à {qid}…")
        traced_note = run_team_traced(qid, list(cfg.targets), *params)
        record = LAST_RECORD[qid]
        train_score = score_of(record, cfg.scorer)
        feedback = build_feedback(record, cfg.feedback_blocks, cfg.feedback_instruction)
        human_text = ""
        if needs_human_feedback(cfg, step, train_score):
            human_text = gate.ask("feedback", step=step, qid=qid, question=QUESTIONS[QIDS[qid]]["question"], score=train_score,
                                  note=record["note"], feedback=feedback, prefill=HUMAN_FEEDBACK.get((record["candidat"], qid), "")) or ""
            human_interventions += 1
            if human_text.strip():
                add_human_feedback(before, qid, human_text.strip())
                feedback += f"\nRetour humain : {human_text.strip()}"

        opt.zero_feedback()
        opt.backward(traced_note, feedback)
        first_call = len(USAGE)
        log(f"Pas {step} : OptoPrime propose de nouvelles valeurs…")
        update = opt.propose()
        optimizer_tokens = sum(u["prompt_tokens"] + u["new_tokens"] for u in USAGE[first_call:])
        update = {p: clean_value(names[id(p)], str(v)) for p, v in update.items()}
        proposal = {**before, **{names[id(p)]: v for p, v in update.items()}}
        base = dict(pas=step, qid=qid, score_train=round(train_score, 3), feedback=feedback, humain_feedback=bool(human_text.strip()),
                    tokens_optimiseur=optimizer_tokens)
        if proposal == before:
            last_output = USAGE[-1]["new_tokens"] if len(USAGE) > first_call else 0
            event(type="pas", **base, décision="aucune proposition", tokens_réponse_optimiseur=last_output,
                  réponse_tronquée=last_output >= cfg.optimizer_max_tokens, réponse_optimiseur=llm.last_text[-1500:])
            continue

        rejected = {n: proposal[n] for n in changed_targets(proposal)}
        try:
            check_candidate(proposal)
            copied = copied_answer(record, before, proposal)
            reason = f"refusée (recopie la réponse de {qid} : {', '.join(copied)})" if copied else ""
        except ValueError as error:
            reason = f"refusée (invalide : {error})"
        if reason:   # refused before val: no 12 min evaluation for a proposal that cannot be kept
            event(type="pas", **base, candidat=candidate_id(proposal), décision=reason, cibles_modifiées=list(rejected), valeurs=rejected)
            continue

        log(f"Pas {step} : évaluation de la proposition sur {cfg.val_qids}…")
        val, per_q = val_eval(proposal, cfg, gate)
        if cfg.human_selection == "à chaque pas":
            accepted = bool(gate.ask("sélection_pas", step=step, best=best, proposal={"candidat": candidate_id(proposal), "valeurs": proposal,
                                     "val": val, "val_par_question": per_q}))
            human_interventions += 1
            decision = "acceptée (humain)" if accepted else "refusée (humain)"
        else:
            accepted = cfg.auto_accept == "toujours (exploration)" or val > best["val"]
            decision = "acceptée" if accepted else "refusée (pas meilleure sur val)"
        if accepted:
            opt.update(update)
        candidate = {"pas": step, "candidat": candidate_id(proposal), "valeurs": proposal, "val": val, "val_par_question": per_q, "décision": decision}
        candidates.append(candidate)
        if accepted and val > best["val"]:
            best = candidate
        event(type="pas", **base, candidat=candidate["candidat"], val=round(val, 3), val_par_question=per_q, décision=decision,
              cibles_modifiées=changed_targets(proposal), valeurs={n: proposal[n] for n in changed_targets(proposal)})

    final = best
    if cfg.human_selection == "à la fin":
        pool = sorted([c for c in candidates if c["décision"] != "refusée (humain)"], key=lambda c: -c["val"])[:cfg.selection_top_k]
        chosen = gate.ask("sélection_finale", candidates=pool)
        human_interventions += 1
        final = next((c for c in pool if c["candidat"] == chosen), best)
    opt.update({p: final["valeurs"][names[id(p)]] for p in params})

    summary = {
        "run": run_id, "config": asdict(cfg), "départ": {"candidat": candidates[0]["candidat"], "val": seed_val},
        "final": {"candidat": final["candidat"], "pas": final["pas"], "val": final["val"], "val_par_question": final["val_par_question"],
                  "cibles_modifiées": changed_targets(final["valeurs"])},
        "gain_val": final["val"] - seed_val, "pas_effectués": len(candidates) - 1, "interventions_humaines": human_interventions,
    }
    if cfg.measure_test:
        test_rows = {name: [run_candidate(c, q) for q in SPLIT_QIDS["test"]] for name, c in (("départ", seed), ("final", final["valeurs"]))}
        summary["test"] = {name: float(np.mean([score_of(r, cfg.scorer) for r in rows])) for name, rows in test_rows.items()}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    event(type="fin", candidat=final["candidat"], val=round(final["val"], 3), gain=round(summary["gain_val"], 3))
    return summary


# --- One run at a time, in a background thread so the UI stays responsive.
# RUN_STATE survives re-running this cell, so a run started before is still seen (and can still be stopped).
RUN_STATE = globals().get("RUN_STATE") or {"thread": None, "gate": None, "log": [], "status": "aucune exécution", "summary": None}


def running_optimizations():
    return [t for t in threading.enumerate() if t.name == "j6-optimisation" and t.is_alive()]


def start_run(cfg):
    if running_optimizations():
        raise RuntimeError("une optimisation est déjà en cours : l'arrêter d'abord (ou redémarrer la session)")
    cfg.validate()
    gate, lines = HumanGate(), []
    RUN_STATE.update(gate=gate, log=lines, status=f"en cours : {cfg.name}", summary=None)

    def work():
        try:
            RUN_STATE["summary"] = run_optimization(cfg, gate, lines.append)
            RUN_STATE["status"] = f"terminé : {cfg.name}"
        except InterruptedError:
            RUN_STATE["status"] = f"arrêté : {cfg.name}"
        except Exception as error:
            RUN_STATE["status"] = f"erreur : {error!r}"
            lines.append(traceback.format_exc())

    RUN_STATE["thread"] = threading.Thread(target=work, daemon=True, name="j6-optimisation")
    RUN_STATE["thread"].start()


def load_runs():
    """All runs on Drive, newest first, with their config and summary (None while running)."""
    runs = []
    for folder in sorted(RUNS_DIR.iterdir(), reverse=True):
        if (folder / "config.json").exists():
            summary = folder / "summary.json"
            runs.append({"run": folder.name, "config": json.loads((folder / "config.json").read_text(encoding="utf-8")),
                         "summary": json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None,
                         "events": read_jsonl(folder / "events.jsonl")})
    return runs


def runs_table():
    """Benchmark view: one row per run (used again at step 04)."""
    rows = []
    for r in load_runs():
        c, s = r["config"], r["summary"] or {}
        rows.append({
            "run": r["run"], "cibles": ", ".join(c["targets"]), "scoring": c["scorer"], "feedback": "+".join(c["feedback_blocks"]),
            "humain feedback": c["human_feedback"], "humain sélection": c["human_selection"], "acceptation auto": c["auto_accept"],
            "optimiseur": c["optimizer_llm"], "pas": s.get("pas_effectués"), "val départ": round(s["départ"]["val"], 3) if s else None,
            "val final": round(s["final"]["val"], 3) if s else None, "gain val": round(s["gain_val"], 3) if s else None,
            "interventions": s.get("interventions_humaines"),
            "tokens optimiseur": sum(e.get("tokens_optimiseur", 0) for e in r["events"]), "statut": "terminé" if s else "en cours / interrompu",
        })
    return pd.DataFrame(rows)

# %% [markdown 145] ### 02.2 Interface

# %% [cellule 147]
import gradio as gr

TARGET_CHOICES = [(f"{c.kind} · {c.name}", c.name) for c in COMPONENTS.values()]
QID_CHOICES = [(f"{q} ({SPLITS[i]})", q) for q, i in QIDS.items() if SPLITS[i] != "test"]
SCORER_HELP = {
    "couverture": "part des faits attendus présents dans la note",
    "précision": "part des citations validées par le juge",
    "équilibré": "moyenne couverture et précision",
    "équilibré, pénalité coût": "équilibré, moins 0.1 par baseline de tokens en plus",
}


def config_from_form(name, targets, scorer, blocks, instruction, hf, hf_steps, hf_threshold, hs, top_k, auto_accept,
                     train_qids, val_qids, steps, memory_size, optimizer_llm, measure_test):
    return OptimConfig(name=name or "run", targets=list(targets), scorer=scorer, feedback_blocks=list(blocks), feedback_instruction=instruction,
                       human_feedback=hf, human_feedback_steps=int(hf_steps), human_feedback_threshold=float(hf_threshold),
                       human_selection=hs, selection_top_k=int(top_k), auto_accept=auto_accept, train_qids=list(train_qids),
                       val_qids=list(val_qids), steps=int(steps), memory_size=int(memory_size), optimizer_llm=optimizer_llm,
                       measure_test=bool(measure_test))


def build_config(*form):
    try:
        cfg = config_from_form(*form).validate()
        return json.dumps(asdict(cfg), ensure_ascii=False, indent=2), "Configuration valide."
    except ValueError as error:
        return gr.skip(), f"⚠️ {error}"


def launch(config_json, api_key):
    try:
        cfg = OptimConfig(**json.loads(config_json))
        if cfg.optimizer_llm != "Qwen local":   # the key is never written to config.json
            variable = f"{cfg.optimizer_llm.split('/')[0].upper()}_API_KEY"
            if api_key:
                os.environ[variable] = api_key
            elif not os.environ.get(variable) and IN_COLAB:   # Colab secret with the same name (key icon, left panel)
                from google.colab import userdata
                os.environ[variable] = userdata.get(variable)
            if not os.environ.get(variable):
                raise ValueError(f"clé API manquante : champ « Clé API » ou secret Colab {variable}")
        start_run(cfg)
        return f"Lancé : {cfg.name}"
    except Exception as error:
        return f"⚠️ {error}"


def stop():
    if RUN_STATE["gate"] is not None:
        RUN_STATE["gate"].stop.set()
    return "Arrêt demandé : le pas en cours se termine, puis l'exécution s'arrête."


def candidate_values(candidate):
    return "\n\n".join(f"### {n}\n{candidate['valeurs'][n]}" for n in changed_targets(candidate["valeurs"])) or "(identique à la partie 1)"


def refresh_human(shown_id):
    """Polled every 2 s: updates the human tab only when a new request arrives (so typing is never overwritten)."""
    gate = RUN_STATE["gate"]
    pending = gate.pending if gate else None
    status = f"**Statut** : {RUN_STATE['status']}"
    log = "\n".join(RUN_STATE["log"][-40:])
    if pending is None:
        hidden = [gr.update(visible=False)] * 3
        return [status, log, "Aucune demande en attente.", *hidden, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), None]
    if pending["id"] == shown_id:
        return [status, log] + [gr.skip()] * 12
    kind = pending["kind"]
    show = [gr.update(visible=kind == "feedback"), gr.update(visible=kind == "sélection_pas"), gr.update(visible=kind == "sélection_finale")]
    if kind == "feedback":
        header = f"**Pas {pending['step']} · {pending['qid']}** · score d'entraînement {pending['score']:.2f}\n\n> {pending['question']}"
        return [status, log, header, *show, pending["note"], pending["feedback"], pending["prefill"], gr.skip(), gr.skip(), gr.skip(), gr.skip(), pending["id"]]
    if kind == "sélection_pas":
        best, proposal = pending["best"], pending["proposal"]
        header = f"**Pas {pending['step']}** · proposition {proposal['candidat']} : val **{proposal['val']:.3f}** (meilleur actuel {best['candidat']} : {best['val']:.3f})"
        table = pd.DataFrame({"meilleur actuel": best["val_par_question"], "proposition": proposal["val_par_question"]}).reset_index(names="question")
        return [status, log, header, *show, gr.skip(), gr.skip(), gr.skip(), table, candidate_values(proposal), gr.skip(), gr.skip(), pending["id"]]
    pool = pending["candidates"]
    header = f"**Fin de l'exécution** : choisir le candidat final parmi les {len(pool)} meilleurs sur val."
    table = pd.DataFrame([{"candidat": c["candidat"], "pas": c["pas"], "val": round(c["val"], 3), **c["val_par_question"],
                           "cibles modifiées": ", ".join(changed_targets(c["valeurs"]))} for c in pool])
    radio = gr.update(choices=[c["candidat"] for c in pool], value=pool[0]["candidat"])
    return [status, log, header, *show, gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), table, radio, pending["id"]]


def answer(value):
    if RUN_STATE["gate"] is not None:
        RUN_STATE["gate"].answer(value)
    return "Réponse envoyée."


def inspect_run(run_name):
    run = next((r for r in load_runs() if r["run"] == run_name), None)
    if run is None:
        return "", pd.DataFrame(), gr.update(choices=[])
    steps = pd.DataFrame([{k: e.get(k) for k in ("type", "pas", "qid", "score_train", "humain_feedback", "candidat", "val", "décision",
                                                 "cibles_modifiées", "tokens_optimiseur")} for e in run["events"]])
    cands = [e["candidat"] for e in run["events"] if e.get("candidat")]
    return json.dumps({"config": run["config"], "summary": run["summary"]}, ensure_ascii=False, indent=2, default=str), steps, gr.update(choices=list(dict.fromkeys(cands)))


def inspect_candidate(run_name, cid):
    run = next((r for r in load_runs() if r["run"] == run_name), None)
    if run is None or not cid:
        return "", pd.DataFrame()
    changes = next((e.get("valeurs") for e in run["events"] if e.get("candidat") == cid and e.get("valeurs")), {}) or {}
    values = "\n\n".join(f"### {n}\n{v}" for n, v in changes.items()) or "(identique à la partie 1)"
    rows = [{"question": r["qid"], "split": r["split"], "score": round(score_of(r, run["config"]["scorer"]), 3), "couverture": r["couverture"],
             "précision": r["précision citations"], "appels LLM": r["appels LLM"], "erreur": r.get("erreur", ""), "note": r["note"][:300]}
            for (c, q, m, s), r in _EVALS.items() if c == cid]
    return values, pd.DataFrame(rows)


with gr.Blocks(title="J6 · Optimisation de l'équipe d'agents") as demo:
    gr.Markdown("## Optimisation de l'équipe d'agents de veille · OpenTrace (OptoPrime)")
    with gr.Tab("Lancer"):
        with gr.Row():
            with gr.Column():
                name = gr.Textbox("prompts-auto", label="Nom de l'exécution")
                targets = gr.CheckboxGroup(TARGET_CHOICES, value=["SUPERVISOR_SYSTEM", "WRITER_SYSTEM"], label="1 · Cibles d'optimisation")
                scorer = gr.Radio(list(SCORERS), value="équilibré", label="2 · Scoring",
                                  info=" ; ".join(f"{k} : {v}" for k, v in SCORER_HELP.items()))
                preset = gr.Dropdown(list(FEEDBACK_PRESETS), value="juge", label="3 · Feedback : méthode de départ")
                blocks = gr.CheckboxGroup(list(FEEDBACK_BLOCKS), value=FEEDBACK_PRESETS["juge"], label="Blocs du feedback (modifiables)")
                instruction = gr.Textbox(label="Consigne ajoutée à chaque feedback (nouvelle méthode, facultatif)", lines=2,
                                         placeholder="ex. : chaque citation doit reprendre un identifiant exact renvoyé par un outil")
            with gr.Column():
                hf = gr.Radio(HUMAN_FEEDBACK_POLICIES, value="jamais", label="4 · Feedback humain")
                with gr.Row():
                    hf_steps = gr.Number(2, precision=0, label="« au début » : nombre de pas")
                    hf_threshold = gr.Slider(0, 1, 0.5, step=0.05, label="« si score bas » : seuil")
                hs = gr.Radio(HUMAN_SELECTION_POLICIES, value="jamais", label="5 · Sélection humaine des candidats")
                with gr.Row():
                    top_k = gr.Number(3, precision=0, label="« à la fin » : k meilleurs")
                    auto_accept = gr.Radio(AUTO_ACCEPT_POLICIES, value="si meilleur sur val", label="Acceptation sans humain")
                train_qids = gr.CheckboxGroup(QID_CHOICES, value=SPLIT_QIDS["dev"], label="Questions d'entraînement (une par pas, à tour de rôle)")
                val_qids = gr.CheckboxGroup(QID_CHOICES, value=SPLIT_QIDS["val"], label="Questions de validation (chaque proposition)")
                with gr.Row():
                    steps = gr.Number(4, precision=0, label="Pas")
                    memory_size = gr.Number(0, precision=0, label="Mémoire OptoPrime")
                    measure_test = gr.Checkbox(False, label="Mesurer sur test à la fin")
                optimizer_llm = gr.Dropdown(list(dict.fromkeys([OPTIMIZER_LLM, "Qwen local", API_MODEL])), value=OPTIMIZER_LLM,
                                            allow_custom_value=True, label="LLM de l'optimiseur (nom LiteLLM)")
                api_key = gr.Textbox(type="password", label="Clé API (vide = secret Colab OPENROUTER_API_KEY ; jamais enregistrée)")
        form = [name, targets, scorer, blocks, instruction, hf, hf_steps, hf_threshold, hs, top_k, auto_accept,
                train_qids, val_qids, steps, memory_size, optimizer_llm, measure_test]
        with gr.Row():
            build_button = gr.Button("Construire la config")
            run_button = gr.Button("Lancer", variant="primary")
            stop_button = gr.Button("Arrêter", variant="stop")
        message = gr.Markdown()
        config_json = gr.Code(language="json", label="config.json (exécuté tel quel, modifiable)", interactive=True)
        status = gr.Markdown()
        log = gr.Textbox(label="Journal", lines=12, max_lines=12, autoscroll=True)
        preset.change(lambda p: FEEDBACK_PRESETS[p], preset, blocks)
        build_button.click(build_config, form, [config_json, message])
        run_button.click(launch, [config_json, api_key], message)
        stop_button.click(stop, None, message)

    with gr.Tab("Intervention humaine"):
        human_header = gr.Markdown("Aucune demande en attente.")
        with gr.Group(visible=False) as feedback_box:
            note_view = gr.Textbox(label="Note produite", lines=8, interactive=False)
            auto_view = gr.Textbox(label="Feedback automatique", lines=8, interactive=False)
            human_text = gr.Textbox(label="Votre feedback (ajouté au feedback automatique)", lines=3)
            with gr.Row():
                send_feedback = gr.Button("Envoyer", variant="primary")
                skip_feedback = gr.Button("Rien à ajouter")
        with gr.Group(visible=False) as step_box:
            step_table = gr.Dataframe(label="Score sur val par question")
            step_values = gr.Markdown()
            with gr.Row():
                accept = gr.Button("Accepter", variant="primary")
                reject = gr.Button("Refuser")
        with gr.Group(visible=False) as final_box:
            final_table = gr.Dataframe(label="Meilleurs candidats sur val")
            final_choice = gr.Radio([], label="Candidat final")
            choose = gr.Button("Choisir", variant="primary")
        human_message = gr.Markdown()
        shown = gr.State(None)
        send_feedback.click(answer, human_text, human_message)
        skip_feedback.click(lambda: answer(""), None, human_message)
        accept.click(lambda: answer(True), None, human_message)
        reject.click(lambda: answer(False), None, human_message)
        choose.click(answer, final_choice, human_message)

    with gr.Tab("Exécutions"):
        refresh_runs = gr.Button("Rafraîchir")
        runs_view = gr.Dataframe(label="Toutes les exécutions (benchmark)")
        refresh_runs.click(runs_table, None, runs_view)

    with gr.Tab("Inspecteur"):
        with gr.Row():
            run_choice = gr.Dropdown([], label="Exécution")
            load_list = gr.Button("Charger la liste")
        run_meta = gr.Code(language="json", label="config + summary")
        step_view = gr.Dataframe(label="Pas à pas (events.jsonl)")
        cand_choice = gr.Dropdown([], label="Candidat")
        cand_values = gr.Markdown()
        cand_rows = gr.Dataframe(label="Exécutions de ce candidat (cache j6_evals)")
        load_list.click(lambda: gr.update(choices=[r["run"] for r in load_runs()]), None, run_choice)
        run_choice.change(inspect_run, run_choice, [run_meta, step_view, cand_choice])
        cand_choice.change(inspect_candidate, [run_choice, cand_choice], [cand_values, cand_rows])

    timer = gr.Timer(2)
    timer.tick(refresh_human, shown, [status, log, human_header, feedback_box, step_box, final_box, note_view, auto_view, human_text,
                                       step_table, step_values, final_table, final_choice, shown])
    demo.load(build_config, form, [config_json, message])
    demo.load(runs_table, None, runs_view)
    demo.load(lambda: gr.update(choices=[r["run"] for r in load_runs()]), None, run_choice)

demo.queue().launch(share=IN_COLAB, inline=True, prevent_thread_lock=True)

# %% [markdown 148] ### 02.3 Tableau des runs

# %% [cellule 150]
runs_table()

# %% [markdown 151] ## 03 · Produire des résultats : stratégies d'optimisation

# %% [cellule 153]
from dataclasses import replace

OPTIMIZER = "Qwen local"   # S1-S6 ran with the local Qwen: same optimizer for all of them, otherwise the benchmark compares optimizers
PROMPT_TARGETS = ["SUPERVISOR_SYSTEM", "WRITER_SYSTEM"]
CITATION_TARGETS = ["WRITER_SYSTEM", "SPECIALIST_ARTICLES", "SPECIALIST_BREVETS", "SPECIALIST_BIBLIOGRAPHIE", "normalize_citations"]
CITATION_HINT = ("La plupart des citations fausses désignent une source introuvable : gabarit recopié (<numéro>), numéro de rapport, "
                 "« non trouvé » ou clé inventée. Chaque citation doit reprendre un identifiant exact renvoyé par un outil.")
COMMON = dict(steps=3, scorer="équilibré", optimizer_llm=OPTIMIZER, train_qids=list(SPLIT_QIDS["dev"]), val_qids=list(SPLIT_QIDS["val"]))

STRATEGIES = {c.name: c.validate() for c in [
    OptimConfig(name="S1-auto-prompts", targets=PROMPT_TARGETS, **COMMON),
    OptimConfig(name="S2-auto-citations", targets=CITATION_TARGETS, feedback_instruction=CITATION_HINT, **COMMON),
    OptimConfig(name="S3-auto-global", targets=list(COMPONENTS), feedback_blocks=list(FEEDBACK_PRESETS["juge + trace"]), **COMMON),
    OptimConfig(name="S4-humain-feedback", targets=PROMPT_TARGETS, human_feedback="au début puis auto", human_feedback_steps=1, **COMMON),
    OptimConfig(name="S5-humain-sélection", targets=PROMPT_TARGETS, human_selection="à chaque pas", **COMMON),
    OptimConfig(name="S6-auto-diagnostic", targets=CITATION_TARGETS, feedback_blocks=list(FEEDBACK_PRESETS["juge + diagnostic"]),
                feedback_instruction=CITATION_HINT, **COMMON),
]}

if OPTIMIZER_LLM != "Qwen local":   # API key found (configuration cell): S2 again, with the remote optimizer as the only change
    STRATEGIES["S7-api-citations"] = replace(STRATEGIES["S2-auto-citations"], name="S7-api-citations", optimizer_llm=OPTIMIZER_LLM).validate()


def finished_run(name, exact=True):
    """Latest finished run of a strategy. exact=True: only with its current configuration (the queue reruns a changed strategy);
    exact=False: falls back on a run with an older configuration (the benchmark shows first results while the rerun is pending)."""
    runs = [r for r in load_runs() if r["config"]["name"] == name and r["summary"]]
    same = [r for r in runs if r["config"] == asdict(STRATEGIES[name])]
    return (same or ([] if exact else runs) or [None])[0]


def is_current(run):
    return run is not None and run["config"] == asdict(STRATEGIES[run["config"]["name"]])


def run_queue(names):
    """Runs strategies one after the other in the background; waits for a running optimization instead of failing,
    skips finished strategies, and reports any error in the journal (interface, tab Lancer)."""
    def work():
        try:
            for name in names:
                while running_optimizations():
                    time.sleep(10)
                if finished_run(name):
                    continue
                start_run(STRATEGIES[name])
                RUN_STATE["thread"].join()
                if not RUN_STATE["status"].startswith("terminé"):
                    break
        except Exception:
            RUN_STATE["log"].append("File d'attente interrompue :\n" + traceback.format_exc())

    queue = threading.Thread(target=work, daemon=True, name="j6-file")
    queue.start()
    return queue


pd.DataFrame([{"stratégie": c.name, "cibles": len(c.targets), "feedback": "+".join(c.feedback_blocks), "consigne": bool(c.feedback_instruction),
               "feedback humain": c.human_feedback, "sélection humaine": c.human_selection, "pas": c.steps,
               "terminée": finished_run(c.name) is not None} for c in STRATEGIES.values()])

# %% [markdown 154] ### 03.1 Lancer les stratégies

# %% [cellule 156]
#run_queue(["S1-auto-prompts", "S2-auto-citations", "S3-auto-global", "S6-auto-diagnostic"])   # full auto, unattended
run_queue(["S4-humain-feedback", "S5-humain-sélection"])                                          # human in the loop, UI open
#run_queue(["S7-api-citations"])                                                                   # only if an API key was found
print(RUN_STATE["status"])

# %% [cellule 158]
print(RUN_STATE["status"])
print("\n".join(RUN_STATE["log"][-8:]))
print("file d'attente active :", any(t.name == "j6-file" and t.is_alive() for t in threading.enumerate()))

# %% [markdown 161] ### 03.2 Améliorer : combiner les deux stratégies utiles

# %% [cellule 163]
def best_run(name):
    """Finished run of a strategy with the highest gain on val, whatever its configuration (first try or rerun)."""
    runs = [r for r in load_runs() if r["config"]["name"] == name and r["summary"]]
    return max(runs, key=lambda r: r["summary"]["gain_val"], default=None)


def final_values(name):
    """Values of the best final candidate of a strategy that differ from part 1 ({} if nothing was changed)."""
    run = best_run(name)
    diffs = {r["candidat"]: r["diff"] for r in read_jsonl(CANDIDATES_PATH)}
    if run:
        print(f"{name} : run {run['run']} (gain val {run['summary']['gain_val']:+.3f})")
    return diffs.get(run["summary"]["final"]["candidat"], {}) if run else {}


def val_summary(candidate):
    rows = evaluate_candidate(candidate, SPLIT_QIDS["val"]).to_dict("records")
    return {"candidat": candidate_id(candidate), "score équilibré": np.mean([score_of(r, "équilibré") for r in rows]),
            "couverture": np.mean([r["couverture"] for r in rows]), "précision": np.mean([r["précision citations"] for r in rows]),
            "tokens / question": np.mean([r["tokens"] for r in rows])}


s1_values, s6_values = final_values("S1-auto-prompts"), final_values("S6-auto-diagnostic")
if not s1_values or not s6_values:
    print("S1 ou S6 n'a jamais modifié de composant : pas de combinaison possible.")
else:
    COMBINED = {**{k: v for k, v in s6_values.items() if k.startswith("SPECIALIST_")}, **s1_values}
    combination = pd.DataFrame({"départ": val_summary({}), "S1": val_summary(s1_values), "S6": val_summary(s6_values),
                                "S1 + S6": val_summary(COMBINED)}).T
    display(combination.round(3))

# %% [markdown 165] ## 04 · Benchmark et analyse

# %% [cellule 167]
VAL_NOISE = float(sampled_v2[sampled_v2["split"] == "val"]
                  .assign(score=lambda d: (d["couverture"] + d["précision citations"]) / 2)
                  .groupby("run")["score"].mean().std())
_DIFFS = {r["candidat"]: r["diff"] for r in read_jsonl(CANDIDATES_PATH)}   # candidate id -> values that differ from part 1


def mean_metrics(cid, qids):
    rows = [r for (c, q, m, s), r in _EVALS.items() if c == cid and q in qids and m == "glouton" and not r.get("erreur")]
    return {m: float(np.mean([r[m] for r in rows])) if rows else float("nan") for m in ("couverture", "précision citations", "appels LLM", "tokens")}


def test_score(cid, scorer):
    """Final check, once per candidate (cached): mean score on the test questions."""
    rows = evaluate_candidate(_DIFFS.get(cid, {}), SPLIT_QIDS["test"])
    return float(np.mean([score_of(r, scorer) for r in rows.to_dict("records")]))


def benchmark(measure_test=False):
    rows = []
    for name, cfg in STRATEGIES.items():
        run = finished_run(name, exact=False)
        if run is None:
            continue
        s, steps = run["summary"], [e for e in run["events"] if e["type"] == "pas"]
        seed, final = s["départ"]["candidat"], s["final"]["candidat"]
        seed_m, final_m = mean_metrics(seed, cfg.val_qids), mean_metrics(final, cfg.val_qids)
        times = [datetime.fromisoformat(e["time"]) for e in run["events"]]
        row = {
            "stratégie": name, "run": run["run"], "configuration": "actuelle" if is_current(run) else "ancienne (à relancer)", "val départ": s["départ"]["val"], "val final": s["final"]["val"], "gain val": s["gain_val"],
            "au-dessus du bruit": s["gain_val"] > VAL_NOISE,
            "Δ couverture val": final_m["couverture"] - seed_m["couverture"],
            "Δ précision val": final_m["précision citations"] - seed_m["précision citations"],
            "propositions": sum(1 for e in steps if e.get("candidat")),
            "acceptées": sum(e.get("décision", "").startswith("acceptée") for e in steps),
            "interventions humaines": s["interventions_humaines"],
            "tokens optimiseur": sum(e.get("tokens_optimiseur", 0) for e in steps),
            "tokens agents / question": final_m["tokens"], "durée (min)": (max(times) - min(times)).total_seconds() / 60,
            "cibles modifiées": ", ".join(s["final"]["cibles_modifiées"]) or "aucune",
        }
        if measure_test:
            row["test départ"], row["test final"] = test_score(seed, cfg.scorer), test_score(final, cfg.scorer)
            row["gain test"] = row["test final"] - row["test départ"]
        rows.append(row)
    return pd.DataFrame(rows).set_index("stratégie") if rows else pd.DataFrame()


print(f"Seuil de bruit sur val (écart-type entre runs du score équilibré, baseline échantillonnée) : {VAL_NOISE:.3f}")
bench = benchmark(measure_test=False)   # measure_test=True: final check on test, ≈ 12 min per new candidate, then cached
bench.round(3)

# %% [markdown 169] ### 04.1 Figures pour les slides

# %% [cellule 171]
if bench.empty:
    print("Pas encore de stratégie terminée : lancer 03.1, puis réexécuter cette cellule.")
else:
    import matplotlib.pyplot as plt

    SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]   # fixed order: one color per strategy, never re-assigned
    TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e7e7e7"
    COLOR = {name: SERIES[i] for i, name in enumerate(STRATEGIES)}


    def style(ax, grid_axis):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


    def save_figure(fig, name):
        for folder in (Path("."), OUT_DIR):
            fig.savefig(folder / name, dpi=200, bbox_inches="tight")


    # 1. Gain on val per strategy, against the noise band
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(bench) + 1.2))
    names = list(bench.index)[::-1]
    ax.axvspan(-VAL_NOISE, VAL_NOISE, color=GRID, zorder=0)
    ax.barh(names, bench.loc[names, "gain val"], color=SERIES[0], height=0.5)   # one series: one color, no legend
    for y, name in enumerate(names):
        gain = bench.loc[name, "gain val"]
        ax.text(gain + (0.004 if gain >= 0 else -0.004), y, f"{gain:+.3f}", va="center", ha="left" if gain >= 0 else "right", color=TEXT, fontsize=9)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    limit = 1.3 * max(0.05, VAL_NOISE, bench["gain val"].abs().max())   # symmetric axis, readable even when every gain is 0
    ax.set_xlim(-limit, limit)
    ax.set_title("Gain du score équilibré sur val (zone grise : bruit entre runs)", loc="left", color=TEXT, fontsize=11)
    style(ax, "x")
    save_figure(fig, "benchmark_gain_val.png")
    plt.show()

    # 2. Best val score so far, step by step
    fig, ax = plt.subplots(figsize=(8, 4))
    for name in bench.index:
        events = finished_run(name, exact=False)["events"]
        best, xs, ys = None, [], []
        for e in events:
            if e["type"] == "départ":
                best = e["val"]
            elif e["type"] == "pas" and e.get("décision", "").startswith("acceptée"):
                best = max(best, e["val"])
            if e["type"] in ("départ", "pas"):
                xs.append(e.get("pas", 0))
                ys.append(best)
        ax.plot(xs, ys, color=COLOR[name], linewidth=2, marker="o", markersize=5, label=name)
    ax.set_xticks(range(0, max(c.steps for c in STRATEGIES.values()) + 1))
    ax.set_xlabel("pas", color=MUTED)
    ax.set_ylabel("meilleur score sur val", color=MUTED)
    ax.set_title("Meilleur candidat sur val au fil des pas", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax, "y")
    save_figure(fig, "benchmark_val_par_pas.png")
    plt.show()

# %% [cellule 173]
if bench.empty:
    print("Pas encore de stratégie terminée : lancer 03.1, puis réexécuter cette cellule.")
else:
    # Per question on val: where each strategy gains or loses (same questions for every strategy)
    seed_per_question = next(e["val_par_question"] for e in finished_run(bench.index[0], exact=False)["events"] if e["type"] == "départ")
    per_question = pd.DataFrame({"départ": seed_per_question,
                                 **{name: finished_run(name, exact=False)["summary"]["final"]["val_par_question"] for name in bench.index}})
    display(per_question.round(3))

# %% [cellule 175]
if bench.empty:
    print("Pas encore de stratégie terminée : lancer 03.1, puis réexécuter cette cellule.")
else:
    # What the best strategy changed, compared with part 1 (for the analysis slide)
    best_name = bench["gain val"].idxmax()
    best_cid = finished_run(best_name, exact=False)["summary"]["final"]["candidat"]
    print(f"Meilleure stratégie sur val : {best_name} (candidat {best_cid}, gain {bench.loc[best_name, 'gain val']:+.3f})\n")
    for component, value in _DIFFS.get(best_cid, {}).items():
        print(f"===== {component}")
        print("\n".join(difflib.unified_diff(SEED_CANDIDATE[component].splitlines(), value.splitlines(), "partie 1", best_name, lineterm="")) or value)

# %% [markdown 177] ### 04.2 `results.json` complet

# %% [cellule 179]
results_path = OUT_DIR / "results.json"
results = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else globals().get("results", {})
shown = {name: finished_run(name, exact=False) or {} for name in STRATEGIES}
results["optimisation"] = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "engine": {"library": "OpenTrace (trace-opt)", "optimizer": "OptoPrime", "optimizer_llm": OPTIMIZER, "measure": "v2"},
    "val_noise": VAL_NOISE,
    "strategies": {name: {"config_actuelle": asdict(cfg), "run": shown[name].get("run"), "config_du_run": shown[name].get("config"),
                          "summary": shown[name].get("summary"),
                          "candidate_final": _DIFFS.get((shown[name].get("summary") or {}).get("final", {}).get("candidat"), {})}
                   for name, cfg in STRATEGIES.items()},
    "benchmark": json.loads(bench.reset_index().to_json(orient="records", force_ascii=False)),
    "all_runs": [{"run": r["run"], "config": r["config"], "summary": r["summary"], "events": r["events"]} for r in load_runs()],
    "figures": ["benchmark_gain_val.png", "benchmark_val_par_pas.png"],
}
if "combination" in globals():
    results["optimisation"]["combinaison_S1_S6"] = {"values": COMBINED, "val": json.loads(combination.to_json(orient="index", force_ascii=False))}
if "test_check" in globals():
    results["optimisation"]["test"] = json.loads(test_check.to_json(orient="records", force_ascii=False))
results["optimisation"]["feedback_humain"] = read_jsonl(HUMAN_PATH)
if (DRIVE_DIR / "j6_decisions_humaines.jsonl").exists():
    results["optimisation"]["décisions_humaines"] = read_jsonl(DRIVE_DIR / "j6_decisions_humaines.jsonl")
if "seeds_test" in globals():
    results["optimisation"]["test_3_graines"] = json.loads(seeds_test.to_json(orient="records", force_ascii=False))
path = save_output("results.json", json.dumps(results, ensure_ascii=False, indent=2, default=str))
print(f"results.json enregistré ({path}) : {len(bench)} stratégie(s) dans le benchmark, {len(results['optimisation']['all_runs'])} runs, "
      f"test {'inclus' if 'test' in results['optimisation'] else 'absent'}")


# %% [cellule 180]
# Decisive check: do the only two gains (first try of S1 and S6) hold on the 3 test questions never seen?
def test_metrics(label, cid):
    """Test score of a candidate; a stored failure (error during the run) is measured again instead of being read back as 0."""
    for key in [k for k, r in _EVALS.items() if k[0] == cid and k[1] in SPLIT_QIDS["test"] and r.get("erreur")]:
        print(f"{label} · {key[1]} : nouvel essai après l'erreur « {_EVALS.pop(key)['erreur']} »")
    torch.cuda.empty_cache()
    rows = evaluate_candidate(_DIFFS.get(cid, {}), SPLIT_QIDS["test"]).to_dict("records")
    return {"version": label, "candidat": cid, "score équilibré": np.mean([score_of(r, "équilibré") for r in rows]),
            "couverture": np.mean([r["couverture"] for r in rows]), "précision": np.mean([r["précision citations"] for r in rows]),
            "tokens / question": np.mean([r["tokens"] for r in rows]),
            "échecs": ", ".join(f"{r['qid']} ({r['erreur'][:60]})" for r in rows if r.get("erreur")) or "aucun"}


if best_run("S1-auto-prompts") and best_run("S6-auto-diagnostic"):
    test_check = pd.DataFrame([test_metrics("départ", candidate_id({})),
                               test_metrics("S1 (meilleur passage)", best_run("S1-auto-prompts")["summary"]["final"]["candidat"]),
                               test_metrics("S6 (meilleur passage)", best_run("S6-auto-diagnostic")["summary"]["final"]["candidat"])])
    display(test_check.round(3))
else:
    print("S1 et S6 doivent être terminées (03.1).")

# %% [cellule 182]
for r in sorted(load_runs(), key=lambda r: r["run"]):
    if r["config"].get("loop_version") != 3 or not r["summary"]:
        continue
    for e in (e for e in r["events"] if e["type"] == "pas"):
        print(f"{r['config']['name']:20} pas {e['pas']} ({e['qid']}) | val {e.get('val', '-')} | {e['décision']} | {', '.join(e.get('cibles_modifiées', []))}")
        if e["décision"] == "aucune proposition":
            print("    réponse de l'optimiseur (fin) :", e.get("réponse_optimiseur", "")[-300:].replace("\n", " "))

# %% [cellule 183]
import traceback
with apply_candidate(_DIFFS["e68731077075"]):
    try:
        run_team(team, QUESTIONS[QIDS["q6"]]["question"])
    except Exception:
        traceback.print_exc()

# %% [markdown 184] ### 04.4 Correctifs écrits après la correction du prof (**non exécutés**, faute de temps)

# %% [cellule 185]
# Human traceability: every answer given in the UI (feedback text, step selection, final choice) is logged with time, author, run and step
HUMAN_AUTHOR = "Damien Phan"
HUMAN_LOG_PATH = DRIVE_DIR / "j6_decisions_humaines.jsonl"
HumanGate._untraced_answer = getattr(HumanGate, "_untraced_answer", HumanGate.answer)


def traced_answer(self, value):
    request = self.pending
    if request is not None:
        append_jsonl(HUMAN_LOG_PATH, {
            "time": datetime.now(timezone.utc).isoformat(), "auteur": HUMAN_AUTHOR,
            "run": max((p.name for p in RUNS_DIR.iterdir() if p.is_dir()), default=""),
            "type": request["kind"], "pas": request.get("step"), "qid": request.get("qid"),
            "candidat": (request.get("proposal") or {}).get("candidat"),
            "réponse": value if isinstance(value, (str, bool)) or value is None else str(value),
            "vide": value is None or (isinstance(value, str) and not value.strip())})
    HumanGate._untraced_answer(self, value)


HumanGate.answer = traced_answer

# Feedback without the expected answer: only how many facts and sources are missing, never which ones
FEEDBACK_BLOCKS["faits manquants (nombre)"] = lambda r: [f"{len(r['faits manquants'])} fait(s) attendu(s) absent(s) de la note."] if r.get("faits manquants") else []
FEEDBACK_BLOCKS["sources manquantes (nombre)"] = lambda r: [f"{len(r['sources manquantes'])} source(s) attendue(s) jamais consultée(s)."] if r.get("sources manquantes") else []
COUNT_ONLY = {"faits manquants": "faits manquants (nombre)", "sources manquantes": "sources manquantes (nombre)"}
for name in ("S4-humain-feedback", "S5-humain-sélection"):
    STRATEGIES[name] = replace(STRATEGIES[name], feedback_blocks=[COUNT_ONLY.get(b, b) for b in STRATEGIES[name].feedback_blocks])
    print(name, ":", STRATEGIES[name].feedback_blocks)
print("Journal humain :", HUMAN_LOG_PATH.name)


# %% [cellule 186]
# Does S6 hold on test with sampled agents? Start and S6, 3 seeds x 3 test questions (cached, about 90 min)
S6_CID = best_run("S6-auto-diagnostic")["summary"]["final"]["candidat"]
rows = []
for label, cid in [("départ", candidate_id({})), ("S6", S6_CID)]:
    for seed in SAMPLED_SEEDS:
        recs = evaluate_candidate(_DIFFS.get(cid, {}), SPLIT_QIDS["test"], mode="échantillonné", seed=seed).to_dict("records")
        rows.append({"version": label, "graine": seed,
                     "score équilibré": np.mean([score_of(r, "équilibré") for r in recs]),
                     "couverture": np.mean([r["couverture"] for r in recs]),
                     "précision": np.mean([r["précision citations"] for r in recs]),
                     "échecs": sum(bool(r.get("erreur")) for r in recs)})
seeds_test = pd.DataFrame(rows)
display(seeds_test.round(3))
gains = seeds_test.pivot(index="graine", columns="version", values="score équilibré").eval("S6 - départ")
print(f"Gain de S6 par graine : {', '.join(f'{g:+.3f}' for g in gains)}")
print(f"Gain moyen {gains.mean():+.3f} ± {gains.std():.3f} (bruit 0.080) ; S6 gagne sur {(gains > 0).sum()} graine(s) sur {len(gains)}")


# %% [markdown 187] ### 04.3 Analyse (trame des 3 slides)

# %% [markdown 188] ## Livrables

# %% [cellule 189]

