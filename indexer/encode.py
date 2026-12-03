import json
import os
from typing import Iterable

import tqdm
from blingfire import text_to_sentences
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PayloadSchemaType, VectorParams, TextIndexParams, TokenizerType, PointStruct

from indexer.config import QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME, DATA_DIR, QDRANT_API_KEY, NEURAL_ENCODER
from indexer.live import new_collection_name, publish

BATCH_SIZE = 256

encoder = TextEmbedding(model_name=NEURAL_ENCODER)


def read_records(filename: str) -> Iterable[dict]:
    with open(filename, 'r') as f:
        for line in f:
            yield json.loads(line)


def read_sentence_records(filename: str) -> Iterable[dict]:
    for record in read_records(filename):
        sentences = text_to_sentences(record['text']).split("\n")
        for i in range(len(sentences)):
            yield {
                **record,
                'text': " ".join(sentences[i:i + 1]),
            }


# Put between the page title, the headings and the text in the embedded text.
CONTEXT_SEPARATOR = " / "


def context_prefix(record: dict) -> str:
    """The page title and headings above the text, such as `Page title / Heading / `."""
    titles = [title.strip() for title in record.get('titles') or [] if title and title.strip()]
    return CONTEXT_SEPARATOR.join(titles) + CONTEXT_SEPARATOR if titles else ""


def read_text_records(filename: str, reader=read_records) -> Iterable[str]:
    """The text to embed for each record: its text, after its page title and headings.

    A sentence alone often doesn't say what page it's on: many pages have a
    heading such as "Search" or "API". The stored payload keeps the plain text.
    """
    for record in reader(filename):
        yield context_prefix(record) + record['text']


if __name__ == '__main__':
    qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, api_key=QDRANT_API_KEY,
                                 prefer_grpc=True)

    collection = new_collection_name(COLLECTION_NAME)

    qdrant_client.create_collection(
        collection_name=collection,
        vectors_config=VectorParams(
            size=encoder.embedding_size,
            distance=Distance.COSINE
        )
    )

    records_path = os.path.join(DATA_DIR, 'abstracts.jsonl')
    records_reader = read_sentence_records

    payloads = records_reader(records_path)
    vectors = (
        vector.tolist()
        for vector in encoder.embed(tqdm.tqdm(read_text_records(records_path, reader=records_reader)), parallel=4)
    )

    index_response = qdrant_client.create_payload_index(
        collection_name=collection,
        field_name='sections',
        field_schema=PayloadSchemaType.KEYWORD,
        wait=True
    )

    tags_index_response = qdrant_client.create_payload_index(
        collection_name=collection,
        field_name='tag',
        field_schema=PayloadSchemaType.KEYWORD,
        wait=True
    )

    partition_index_response = qdrant_client.create_payload_index(
        collection_name=collection,
        field_name='partition',
        field_schema=PayloadSchemaType.KEYWORD,
        wait=True
    )

    text_index_response = qdrant_client.create_payload_index(
        collection_name=collection,
        field_name='text',
        field_schema=TextIndexParams(
            type="text",
            tokenizer=TokenizerType.PREFIX,
            min_token_len=1,
            max_token_len=20,
            lowercase=True,
        ),
        wait=True
    )

    def make_points(vectors_iter, payloads_iter):
        for i, (vector, payload) in enumerate(zip(vectors_iter, payloads_iter)):
            yield PointStruct(id=i, vector=vector, payload=payload)

    qdrant_client.upload_points(
        collection_name=collection,
        points=make_points(vectors, payloads),
        batch_size=BATCH_SIZE,
        parallel=2,
        wait=True,
    )

    publish(qdrant_client, COLLECTION_NAME, collection)
