//! Connecting to Qdrant, and the collections this project keeps there.

use qdrant_client::qdrant::{CreateAliasBuilder, PointId};
use qdrant_client::Qdrant;

// The site, sections and skills collections are read through aliases. Each
// night the indexers (`indexer/live.py`) build a new collection and point the
// alias at it at once, so searches never see a collection being rebuilt.

/// A point per line of text of the site, searched by `/api/search`. An alias.
pub const SITE_COLLECTION_NAME: &str = "site-live";
/// Embeddings of word prefixes, for `/api/search` queries shorter than a word.
pub const PREFIX_COLLECTION_NAME: &str = "prefix-cache";
/// A point per section of a page, read by `/md` and the docs MCP server. An alias.
pub const SECTION_COLLECTION_NAME: &str = "sections-live";
/// A point per page, for suggesting pages in place of missing ones.
pub const PAGE_COLLECTION_NAME: &str = "pages";
/// A point per skill of skills.qdrant.tech, searched by `/skills`. An alias.
pub const SKILLS_COLLECTION_NAME: &str = "skills-live";

/// Each alias the service reads, and the collection the indexers rebuilt in
/// place before there were aliases.
const LIVE_ALIASES: [(&str, &str); 3] = [
    (SITE_COLLECTION_NAME, "site"),
    (SECTION_COLLECTION_NAME, "sections"),
    (SKILLS_COLLECTION_NAME, "skills"),
];

/// Point each missing alias of [`LIVE_ALIASES`] at the collection of the same
/// data from before aliases, so the service has something to read until the
/// next nightly index run moves the alias to a collection it built.
pub async fn ensure_live_aliases(client: &Qdrant) -> anyhow::Result<()> {
    let aliases = client.list_aliases().await?.aliases;
    for (alias, collection) in LIVE_ALIASES {
        if aliases.iter().any(|a| a.alias_name == alias) {
            continue;
        }
        if client.collection_exists(collection).await? {
            client
                .create_alias(CreateAliasBuilder::new(collection, alias))
                .await?;
            log::info!("Pointed the {alias} alias at {collection}");
        } else {
            log::warn!("Neither {alias} nor {collection} exists; the next index run makes them");
        }
    }
    Ok(())
}
/// A point per code example, searched by `/snippets/search`.
pub const SNIPPET_COLLECTION_NAME: &str = "snippet-search";

/// `QDRANT_URL`, or the gRPC port of `QDRANT_HOST` over HTTPS, or a local Qdrant.
pub fn qdrant_url() -> String {
    match std::env::var("QDRANT_URL") {
        Ok(url) => url,
        Err(_) => match std::env::var("QDRANT_HOST") {
            Ok(host) => format!("https://{}:6334", host),
            Err(_) => "http://localhost:6334".to_string(),
        },
    }
}

/// A client for [`qdrant_url`], with `QDRANT_API_KEY` if it's set.
pub fn client_from_env() -> anyhow::Result<Qdrant> {
    let mut builder = Qdrant::from_url(&qdrant_url());
    if let Ok(key) = std::env::var("QDRANT_API_KEY") {
        builder = builder.api_key(key);
    }
    Ok(builder.build()?)
}

/// ID of a prefix in [`PREFIX_COLLECTION_NAME`]: its first 8 bytes, zero-padded.
pub fn prefix_to_id(prefix: &str) -> PointId {
    let len = prefix.len();
    PointId::from(u64::from_le_bytes(if len < 8 {
        let mut result = [0_u8; 8];
        result[..len].copy_from_slice(prefix.as_bytes());
        result
    } else {
        prefix.as_bytes()[..8].try_into().unwrap()
    }))
}
