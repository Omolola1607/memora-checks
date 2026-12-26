# Test a LlamaIndex retriever after changing the embedding model

You changed the embedding model or rebuilt your LlamaIndex index. This guide records the source IDs returned for the same questions before and after the change, then compares them to show which questions lost a source. The complete example uses a small in-memory index and deterministic toy embeddings, so it needs no model download, API key or vector database.

## Install

The example below was checked against `llama-index-core` 0.14.26 and `memora-checks` 0.1.14:

```sh
python -m pip install llama-index-core==0.14.26 memora-checks==0.1.14 pytest
```

## With your own retrievers

Keep a small set of questions that matter to your users. Map each question to the stable source ID that should answer it:

```python
from memora_checks import record

questions = {
    "How do I cancel my order?": ["policies/cancellation.md"],
    "Where can I find my invoice?": ["billing/invoices.md"],
}

record(
    "before.jsonl",
    questions,
    lambda question: [
        hit.node.metadata["file_name"]
        for hit in old_retriever.retrieve(question)
    ],
)
record(
    "after.jsonl",
    questions,
    lambda question: [
        hit.node.metadata["file_name"]
        for hit in new_retriever.retrieve(question)
    ],
)
```

LlamaIndex node IDs are often generated when documents are parsed or indexed, so they may change when you rebuild the index. Use an ID that remains stable across builds. Documents loaded with `SimpleDirectoryReader` include `file_name` metadata; it is a useful file-level ID. If you need to distinguish multiple chunks from the same file, add your own stable chunk or source ID instead.

If you use `file_name` as metadata, exclude it from the embedding text. Otherwise the filename itself can affect the vector:

```python
document.excluded_embed_metadata_keys = ["file_name"]
```

Set the retriever's `similarity_top_k` high enough to capture the results you want to inspect. Set Memora's `--k` to the number of results that actually reach your model.

## A complete example you can run now

This example creates four synthetic documents and two in-memory indexes. The second toy embedding deliberately changes how it represents the word `cancel`, causing the cancellation source to move from first place to second. It is a reproducible example of a regression, not a claim about a real embedding model.

Save this as `example.py`:

```python
import hashlib
import re

from llama_index.core import Document, VectorStoreIndex
from llama_index.core.embeddings import BaseEmbedding
from memora_checks import record

STOP_WORDS = {
    "a", "an", "and", "do", "from", "how", "i", "in", "it",
    "my", "our", "the", "to", "when", "your",
}

documents = {
    "cancel.md": "To cancel an order, open the order page before it ships.",
    "ordering.md": "To place an order, add items to your cart. Place the order when ready.",
    "stores.md": "Our stores open from nine to six.",
    "refunds.md": "Refunds reach your card in five days.",
}

questions = {
    "How do I cancel my order?": ["cancel.md"],
    "When do stores open?": ["stores.md"],
}


class ToyEmbeddings(BaseEmbedding):
    revision: str

    def _embed(self, text):
        vector = [0.0] * 4096
        words = [
            word
            for word in re.findall(r"\\w+", text.lower())
            if word not in STOP_WORDS
        ]

        # The toy "after" revision represents "cancel" as "place".
        if self.revision == "after":
            words = ["place" if word == "cancel" else word for word in words]

        for word in words:
            slot = int.from_bytes(
                hashlib.sha256(word.encode()).digest()[:4], "big"
            ) % len(vector)
            vector[slot] += 1.0

        return vector

    def _get_query_embedding(self, query):
        return self._embed(query)

    async def _aget_query_embedding(self, query):
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text):
        return self._embed(text)


def build_retriever(revision):
    docs = [
        Document(
            text=text,
            metadata={"file_name": file_name},
            excluded_embed_metadata_keys=["file_name"],
        )
        for file_name, text in documents.items()
    ]
    index = VectorStoreIndex.from_documents(
        docs,
        embed_model=ToyEmbeddings(revision=revision),
    )
    return index.as_retriever(similarity_top_k=4)


before_retriever = build_retriever("before")
after_retriever = build_retriever("after")

record(
    "before.jsonl",
    questions,
    lambda question: [
        hit.node.metadata["file_name"]
        for hit in before_retriever.retrieve(question)
    ],
)
record(
    "after.jsonl",
    questions,
    lambda question: [
        hit.node.metadata["file_name"]
        for hit in after_retriever.retrieve(question)
    ],
)
print("Saved before.jsonl and after.jsonl")
```

Run it, then compare the first result:

```sh
python example.py
memora-checks before.jsonl after.jsonl --k 1
```

The comparison prints:

```text
recall@1: 1.0 before, 0.5 after (2 questions)
1 worse, 0 better, 0 mixed, 0 lower
  WORSE How do I cancel my order?: lost cancel.md (rank 1 -> rank 2)
```

The cancellation document is still in the top four, but it moved below the first result. If your model receives only the first result, that question has lost its source.

## Make it fail your tests

Memora Checks installs a pytest plugin. Once `example.py` has created the two JSONL files, save this as `test_retrieval.py` in the same directory:

```python
def test_retriever_keeps_its_expected_sources(retrieval_check):
    retrieval_check("before.jsonl", "after.jsonl", k=1)
```

Run:

```sh
python -m pytest -q test_retrieval.py
```

This demonstration test fails on purpose: the toy after-version loses the cancellation source from the first result. In your project, point the fixture at reviewed baseline and candidate files. A regression then fails the test instead of silently reaching production.

## Before you trust the result

- Keep the questions and expected source IDs the same between runs.
- Choose IDs that remain stable when you rebuild the index. A random LlamaIndex node ID is usually not suitable as a cross-build source ID.
- Exclude identifier metadata such as `file_name` from embedding text with `excluded_embed_metadata_keys`.
- Set `similarity_top_k` to at least the number of results you want to record, and set `--k` to the number that reaches your model.
- This checks which source IDs were retrieved. It does not check whether the generated answer is correct.

[The Python package and pytest fixtures](../../python/README.md#inside-pytest) · [LlamaIndex reindex example](../../examples/stale-rag/README.md)
