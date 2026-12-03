"""Rebuild a collection while the service keeps reading the old one.

The service reads the alias `<base>-live`, never a collection by name. Each
run builds a new collection, `<base>_<UTC time>`, and once it's complete,
points the alias at it with one atomic request. Readers never see an empty
or half-filled collection, and a broken run leaves the alias where it was.

https://qdrant.tech/documentation/manage-data/collections/#collection-aliases
"""

import re
import time
from datetime import datetime, timezone

from loguru import logger
from qdrant_client import QdrantClient, models

# A new collection with fewer points than this share of the live one most
# likely comes from a crawl that failed, so the alias keeps the live one.
MIN_SIZE_RATIO = 0.8
# How long to wait for a new collection's indexes before switching anyway.
OPTIMIZE_TIMEOUT_SECONDS = 15 * 60


class SizeCheckError(Exception):
    pass


def live_alias(base: str) -> str:
    return f"{base}-live"


def new_collection_name(base: str, now: datetime | None = None) -> str:
    """A name for this run's collection, such as `site_20261202T235012`."""
    now = now or datetime.now(timezone.utc)
    return f"{base}_{now:%Y%m%dT%H%M%S}"


def is_version(base: str, name: str) -> bool:
    """Whether `name` is a collection [`new_collection_name`] made for `base`."""
    return re.fullmatch(rf"{re.escape(base)}_\d{{8}}T\d{{6}}", name) is not None


def live_collection(client: QdrantClient, base: str) -> str | None:
    """The collection the live alias of `base` points at, if it exists."""
    alias = live_alias(base)
    for description in client.get_aliases().aliases:
        if description.alias_name == alias:
            return description.collection_name
    return None


def _wait_for_optimization(client: QdrantClient, collection: str) -> None:
    deadline = time.monotonic() + OPTIMIZE_TIMEOUT_SECONDS
    while client.get_collection(collection).status == models.CollectionStatus.YELLOW:
        if time.monotonic() > deadline:
            logger.warning(f"{collection} is still optimizing; switching to it anyway")
            return
        time.sleep(5)


def publish(client: QdrantClient, base: str, collection: str) -> None:
    """Point the live alias of `base` at `collection`, then delete old versions.

    Raises `SizeCheckError`, leaving the alias as it is, if `collection` is
    empty or much smaller than the collection the alias points at.
    """
    alias = live_alias(base)
    live = live_collection(client, base)
    # Before the first switch, the service may still read the collection
    # named `base` itself.
    current = live or (base if client.collection_exists(base) else None)

    new_count = client.count(collection, exact=True).count
    current_count = client.count(current, exact=True).count if current else 0
    if new_count == 0 or new_count < MIN_SIZE_RATIO * current_count:
        raise SizeCheckError(
            f"{collection} has {new_count} points and {current} has "
            f"{current_count}; leaving {alias} on {current}"
        )

    _wait_for_optimization(client, collection)

    # Both changes happen in one request, so readers of the alias go from
    # the old collection to the new one with no moment in between.
    operations: list[models.AliasOperations] = []
    if live is not None:
        operations.append(
            models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias))
        )
    operations.append(
        models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=collection, alias_name=alias)
        )
    )
    client.update_collection_aliases(change_aliases_operations=operations)
    logger.info(f"{alias} now points at {collection} ({new_count} points), was {current}")

    # Keep the collection the alias pointed at until now, to roll back to by
    # pointing the alias back. The collection named `base` itself is kept
    # too: the service before aliases reads it. Delete it by hand later.
    keep = {collection, live}
    for description in client.get_collections().collections:
        name = description.name
        if is_version(base, name) and name not in keep:
            client.delete_collection(name)
            logger.info(f"Deleted {name}")
