use std::collections::{HashMap, HashSet};
use std::time::Instant;

use actix_web::{
    get,
    http::header::ContentType,
    web::{Data, Query},
    HttpResponse,
};
use futures::StreamExt;
use qdrant_client::qdrant::point_id::PointIdOptions;
use qdrant_client::qdrant::r#match::MatchValue;
use qdrant_client::qdrant::value::Kind;
use qdrant_client::qdrant::{
    BatchResult, Condition, Expression, Filter, FormulaBuilder, LookupLocationBuilder, PointId,
    PrefetchQuery, Query as QdrantQuery, QueryBatchPointsBuilder, QueryPoints, QueryPointsBuilder,
    RecommendInput, ScoredPoint, Value, VectorInput,
};
use qdrant_client::Qdrant;
use serde::{Deserialize, Serialize};

use crate::embedding::QueryEncoder;
use crate::qdrant::{prefix_to_id, PREFIX_COLLECTION_NAME, SITE_COLLECTION_NAME};

/// Number of results `/api/search` returns.
pub const SEARCH_LIMIT: u64 = 5;
/// With [`Grouping::ByPage`], each query fetches this many times the limit,
/// so enough distinct pages are left after dropping repeats.
const PAGE_FETCH_FACTOR: u64 = 2;
/// With [`Scope::Prefer`] partitions, added to the score of a result in one
/// of them. Scores are cosine similarities, so this is a small nudge.
const PARTITION_BOOST: f32 = 0.1;
/// With [`Scope::Prefer`] sections, added to the score of a result in one of them.
const SECTION_BOOST: f32 = 0.2;
/// With [`Scope::Prefer`], each query re-ranks this many of its best
/// matches, then keeps its limit.
const BOOST_CANDIDATES: u64 = 50;

/// How a search uses the sections or partitions of the current page.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scope<'a> {
    /// Only results in any of these.
    Only(&'a [String]),
    /// Results anywhere, ranking those in any of these higher.
    Prefer(&'a [String]),
}

/// Whether a page can fill more than one result.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Grouping {
    /// Every matching heading or passage is a result, even several from one page.
    None,
    /// One result per page (`url`): its best heading or passage.
    ByPage,
}

impl Grouping {
    /// How many points each query fetches to fill `limit` results.
    fn fetch_limit(self, limit: u64) -> u64 {
        match self {
            Grouping::None => limit,
            Grouping::ByPage => limit * PAGE_FETCH_FACTOR,
        }
    }

    /// The key under which results count as repeats.
    fn key(self, point: &ScoredPoint) -> String {
        let id = || point.id.clone().map(point_id_to_hash).unwrap_or_default();
        match self {
            Grouping::None => id(),
            Grouping::ByPage => match point.payload.get("url").and_then(|v| v.kind.as_ref()) {
                Some(Kind::StringValue(url)) => url.clone(),
                _ => id(),
            },
        }
    }
}
const TEXT_LIMIT: usize = 80;

/// Postprocess search response
///
/// - Highlight matching query in text using `<b>` tag on word boundaries
/// - Limit text length to `TEXT_LIMIT` characters
fn post_process_response_text(text: &str, query: &str) -> String {
    let text = if text.chars().count() > TEXT_LIMIT {
        format!("{}...", &text.chars().take(TEXT_LIMIT).collect::<String>())
    } else {
        text.to_string()
    };

    let escaped_query = regex::escape(query);
    let pattern = format!(r"(^|\W)({})(.*)", escaped_query);

    let mut regex_builder = regex::RegexBuilder::new(&pattern);
    regex_builder.case_insensitive(true).unicode(true);

    let re = regex_builder.build().expect("Failed to compile regex");

    let before = "<b>";
    let after = "</b>";

    let highlighted_text = re.replace_all(&text, |caps: &regex::Captures| {
        format!("{}{}{}{}{}", &caps[1], before, &caps[2], after, &caps[3])
    });

    highlighted_text.to_string()
}

/// The parameters of `/api/search`.
///
/// `section` is the section of the current page, such as `documentation` or
/// `blog`. On docs pages, results come only from the docs; elsewhere, results
/// in the section rank higher, but results from other sections still show.
///
/// `partition` is the docs area of the current page, such as
/// `develop,deploy,cloud,qdrant`. Results in it rank higher, but results in
/// other partitions still show: filtering on it hid the `ecosystem` and
/// `learn` pages from the docs.
#[derive(Deserialize)]
struct Search {
    q: String,
    #[serde(default)]
    section: String,
    #[serde(default)]
    partition: Option<String>,
}

#[derive(Serialize)]
struct ResponseItem {
    pub payload: HashMap<String, Value>,
    pub highlight: String,
}

#[derive(Serialize)]
struct Response {
    pub result: Vec<ResponseItem>,
    pub time: f64,
}

// There are 4 levels of filtering priority:
// 1. Search with text match in header
// 2. Search with text match in body
// 3. Search with no text match in header
// 4. Search with no text match

// We perform all 4 searches in parallel and then merge results

fn get_list_of_title_tags() -> Vec<String> {
    vec![
        "h1".to_string(),
        "h2".to_string(),
        "h3".to_string(),
        "h4".to_string(),
        "h5".to_string(),
        "h6".to_string(),
    ]
}

fn get_list_of_body_tags() -> Vec<String> {
    vec!["p".to_string(), "li".to_string()]
}

fn get_title_text_filter(query: &str) -> Vec<Condition> {
    vec![
        Condition::matches("tag", get_list_of_title_tags()),
        Condition::matches("text", MatchValue::Text(query.to_string())),
    ]
}

fn get_body_text_filter(query: &str) -> Vec<Condition> {
    vec![
        Condition::matches("tag", get_list_of_body_tags()),
        Condition::matches("text", MatchValue::Text(query.to_string())),
    ]
}

fn get_title_filter() -> Vec<Condition> {
    vec![Condition::matches("tag", get_list_of_title_tags())]
}

fn get_recommend_query(
    query: &str,
    conditions: impl IntoIterator<Item = Condition>,
    limit: u64,
) -> QueryPoints {
    QueryPointsBuilder::new(SITE_COLLECTION_NAME)
        .query(RecommendInput {
            positive: vec![prefix_to_id(query).into()],
            ..Default::default()
        })
        .filter(Filter::must(conditions))
        .limit(limit)
        .with_payload(true)
        .lookup_from(LookupLocationBuilder::new(PREFIX_COLLECTION_NAME).build())
        .build()
}

fn get_search_query(
    vector: VectorInput,
    conditions: impl IntoIterator<Item = Condition>,
    limit: u64,
) -> QueryPoints {
    QueryPointsBuilder::new(SITE_COLLECTION_NAME)
        .query(vector)
        .filter(Filter::must(conditions))
        .limit(limit)
        .with_payload(true)
        .build()
}

fn point_id_to_hash(id: PointId) -> String {
    match id.point_id_options {
        None => "".to_string(),
        Some(PointIdOptions::Num(num)) => format!("{}", num),
        Some(PointIdOptions::Uuid(uuid)) => uuid,
    }
}

/// The results of the tiers in order, without repeats under `grouping`.
fn merge_results(results: Vec<BatchResult>, limit: u64, grouping: Grouping) -> Vec<ScoredPoint> {
    let mut seen = HashSet::new();
    let mut res = vec![];
    for batch_result in results {
        for point in batch_result.result {
            if seen.insert(grouping.key(&point)) {
                res.push(point);
            }
        }
        if res.len() >= limit as usize {
            break;
        }
    }
    res.into_iter().take(limit as usize).collect()
}

/// The four filters described above, each narrowed by `conditions`.
fn priority_filters(query: &str, conditions: &[Condition]) -> [Vec<Condition>; 4] {
    let mut filters = [
        get_title_text_filter(query),
        get_body_text_filter(query),
        get_title_filter(),
        vec![],
    ];
    for filter in &mut filters {
        filter.extend(conditions.iter().cloned());
    }
    filters
}

/// `query`, re-ranked so that results matching each condition in `boosts`
/// score its boost higher. Without boosts, `query` unchanged.
fn prefer(query: QueryPoints, boosts: &[(Condition, f32)]) -> QueryPoints {
    if boosts.is_empty() {
        return query;
    }
    let limit = query.limit.unwrap_or(SEARCH_LIMIT);
    let candidates = PrefetchQuery {
        query: query.query,
        filter: query.filter,
        limit: Some(BOOST_CANDIDATES.max(limit)),
        lookup_from: query.lookup_from,
        ..Default::default()
    };
    let terms = boosts.iter().map(|(condition, boost)| {
        Expression::mult_with([
            Expression::constant(*boost),
            Expression::condition(condition.clone()),
        ])
    });
    let score = FormulaBuilder::new(Expression::sum_with(
        std::iter::once(Expression::score()).chain(terms),
    ));
    QueryPointsBuilder::new(query.collection_name)
        .add_prefetch(candidates)
        .query(QdrantQuery::new_formula(score))
        .limit(limit)
        .with_payload(true)
        .build()
}

async fn recommend_request(
    client: &Qdrant,
    conditions: &[Condition],
    boosts: &[(Condition, f32)],
    query: &str,
    limit: u64,
    grouping: Grouping,
) -> anyhow::Result<Vec<ScoredPoint>> {
    let queries = priority_filters(query, conditions)
        .into_iter()
        .map(|filter| {
            let recommend = get_recommend_query(query, filter, grouping.fetch_limit(limit));
            prefer(recommend, boosts)
        })
        .collect::<Vec<_>>();

    match client
        .query_batch(QueryBatchPointsBuilder::new(SITE_COLLECTION_NAME, queries))
        .await
    {
        Ok(response) => {
            log::debug!("Recommend Qdrant time: {:?}", response.time);
            Ok(merge_results(response.result, limit, grouping))
        }
        Err(_) => {
            // TODO: distinguish between 404 and other errors
            Ok(vec![])
        }
    }
}

async fn search_request(
    client: &Qdrant,
    conditions: &[Condition],
    boosts: &[(Condition, f32)],
    query: &str,
    vector: VectorInput,
    limit: u64,
    grouping: Grouping,
) -> anyhow::Result<Vec<ScoredPoint>> {
    let queries = priority_filters(query, conditions)
        .into_iter()
        .map(|filter| {
            let search = get_search_query(vector.clone(), filter, grouping.fetch_limit(limit));
            prefer(search, boosts)
        })
        .collect::<Vec<_>>();

    let response = client
        .query_batch(QueryBatchPointsBuilder::new(SITE_COLLECTION_NAME, queries))
        .await?;
    log::debug!("Search Qdrant time: {:?}", response.time);
    Ok(merge_results(response.result, limit, grouping))
}

async fn search_or_recommend(
    client: &Qdrant,
    encoder: &QueryEncoder,
    conditions: &[Condition],
    boosts: &[(Condition, f32)],
    query: &str,
    do_recommend: bool,
    limit: u64,
    grouping: Grouping,
) -> anyhow::Result<Vec<ScoredPoint>> {
    if do_recommend {
        recommend_request(client, conditions, boosts, query, limit, grouping).await
    } else {
        let vector = encoder.encode(query).await?;
        search_request(client, conditions, boosts, query, vector, limit, grouping).await
    }
}

/// A condition matching any of `values` in `key`, or `None` when there are no values.
fn any_of(key: &str, values: &[String]) -> Option<Condition> {
    match values {
        [] => None,
        [value] => Some(Condition::matches(key, value.clone())),
        _ => Some(Condition::matches(key, values.to_vec())),
    }
}

/// The conditions every result must match, and the conditions of the
/// results to rank higher, with their boosts.
fn scope(sections: Scope, partitions: Scope) -> (Vec<Condition>, Vec<(Condition, f32)>) {
    let mut conditions = vec![];
    let mut boosts = vec![];
    for (key, scope, boost) in [
        ("sections", sections, SECTION_BOOST),
        ("partition", partitions, PARTITION_BOOST),
    ] {
        match scope {
            Scope::Only(values) => conditions.extend(any_of(key, values)),
            Scope::Prefer(values) => boosts.extend(any_of(key, values).map(|c| (c, boost))),
        }
    }
    (conditions, boosts)
}

/// How `/api/search` uses the sections of the current page. On docs pages,
/// course lessons on the same concepts would push out the reference pages,
/// so the docs keep their filter. Elsewhere, such as the course or the blog,
/// the answer is often in the docs, so the sections only rank higher.
fn section_scope(sections: &[String]) -> Scope<'_> {
    if sections == ["documentation"] {
        Scope::Only(sections)
    } else {
        Scope::Prefer(sections)
    }
}

/// Split a comma-separated query parameter, dropping empty items.
pub fn split_list(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Search the site, as `/api/search` does, returning up to `limit` matching
/// headings and passages; with [`Grouping::ByPage`], at most one per page.
///
/// `sections` and `partitions` each narrow or re-rank the search; empty
/// slices do neither.
pub async fn search(
    client: &Qdrant,
    encoder: &QueryEncoder,
    query: &str,
    sections: Scope<'_>,
    partitions: Scope<'_>,
    limit: u64,
    grouping: Grouping,
) -> anyhow::Result<Vec<ScoredPoint>> {
    let (conditions, boosts) = scope(sections, partitions);

    let mut query_stream = vec![];

    if query.len() < 5 {
        query_stream.push(search_or_recommend(
            client,
            encoder,
            &conditions,
            &boosts,
            query,
            true,
            limit,
            grouping,
        ));
    }

    query_stream.push(search_or_recommend(
        client,
        encoder,
        &conditions,
        &boosts,
        query,
        false,
        limit,
        grouping,
    ));

    let mut search_stream = futures::stream::iter(query_stream).buffer_unordered(2);

    while let Some(result) = search_stream.next().await {
        let response = result?;
        if !response.is_empty() {
            return Ok(response);
        }
    }
    Ok(vec![])
}

#[get("/api/search")]
pub async fn query_handler(
    context: Data<Qdrant>,
    encoder: Data<QueryEncoder>,
    search: Query<Search>,
) -> HttpResponse {
    let time_start = Instant::now();

    let Search {
        q,
        section,
        partition,
    } = search.into_inner();

    log::info!("Query: {}", q);

    let sections = split_list(&section);
    let partitions = partition.as_deref().map(split_list).unwrap_or_default();
    let points = match self::search(
        context.get_ref(),
        &encoder,
        &q,
        section_scope(&sections),
        Scope::Prefer(&partitions),
        SEARCH_LIMIT,
        Grouping::ByPage,
    )
    .await
    {
        Ok(points) => points,
        Err(e) => return HttpResponse::InternalServerError().body(e.to_string()),
    };
    log::debug!("response in {:?}", time_start.elapsed());

    // Postprocess search results
    let response_items: Vec<_> = points
        .into_iter()
        .map(|point| {
            let highlight = if let Some(Kind::StringValue(text)) =
                &point.payload.get("text").and_then(|v| v.kind.as_ref())
            {
                post_process_response_text(text, &q)
            } else {
                "".to_string()
            };

            ResponseItem {
                payload: point.payload,
                highlight,
            }
        })
        .collect();

    HttpResponse::Ok().insert_header(ContentType::json()).body(
        serde_json::to_string(&Response {
            result: response_items,
            time: time_start.elapsed().as_micros() as f64 / 1_000_000.0,
        })
        .expect("Failed to serialize response"),
    )
}

#[cfg(test)]
mod tests {
    use qdrant_client::Payload;
    use serde_json::json;

    use super::*;

    fn point(id: u64, url: &str) -> ScoredPoint {
        ScoredPoint {
            id: Some(id.into()),
            payload: Payload::try_from(json!({ "url": url })).unwrap().into(),
            ..Default::default()
        }
    }

    fn tier(points: Vec<ScoredPoint>) -> BatchResult {
        BatchResult { result: points }
    }

    fn ids(points: &[ScoredPoint]) -> Vec<String> {
        points
            .iter()
            .map(|p| p.id.clone().map(point_id_to_hash).unwrap_or_default())
            .collect()
    }

    fn tiers() -> Vec<BatchResult> {
        vec![
            tier(vec![point(1, "/a/"), point(2, "/a/"), point(3, "/b/")]),
            tier(vec![point(3, "/b/"), point(4, "/c/"), point(5, "/a/")]),
            tier(vec![point(6, "/d/")]),
        ]
    }

    #[test]
    fn without_grouping_a_page_can_fill_several_results() {
        assert_eq!(
            ids(&merge_results(tiers(), 4, Grouping::None)),
            ["1", "2", "3", "4"]
        );
    }

    #[test]
    fn by_page_keeps_the_first_hit_of_each_page_in_tier_order() {
        assert_eq!(
            ids(&merge_results(tiers(), 4, Grouping::ByPage)),
            ["1", "3", "4", "6"]
        );
    }

    #[test]
    fn by_page_fetches_more_points_per_query() {
        assert_eq!(Grouping::None.fetch_limit(5), 5);
        assert_eq!(Grouping::ByPage.fetch_limit(5), 10);
    }

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    #[test]
    fn only_filters_on_partition() {
        let (sections, partitions) = (strings(&["documentation"]), strings(&["develop"]));
        let (conditions, boosts) = scope(Scope::Only(&sections), Scope::Only(&partitions));
        assert_eq!(
            conditions,
            [
                Condition::matches("sections", "documentation".to_string()),
                Condition::matches("partition", "develop".to_string()),
            ]
        );
        assert_eq!(boosts, []);
    }

    #[test]
    fn prefer_ranks_partition_without_filtering() {
        let (sections, partitions) = (strings(&["documentation"]), strings(&["develop", "deploy"]));
        let (conditions, boosts) = scope(Scope::Only(&sections), Scope::Prefer(&partitions));
        assert_eq!(
            conditions,
            [Condition::matches("sections", "documentation".to_string())]
        );
        assert_eq!(
            boosts,
            [(
                Condition::matches("partition", partitions.clone()),
                PARTITION_BOOST
            )]
        );
    }

    #[test]
    fn prefer_moves_the_filter_into_the_candidates() {
        let search = get_search_query(vec![0.5, 0.5].into(), get_title_filter(), 10);
        let preferred = Condition::matches("partition", "develop".to_string());
        let boosted = prefer(search.clone(), &[(preferred, PARTITION_BOOST)]);

        assert_eq!(boosted.collection_name, SITE_COLLECTION_NAME);
        assert_eq!(boosted.filter, None);
        assert_eq!(boosted.limit, Some(10));
        assert_eq!(boosted.prefetch.len(), 1);
        assert_eq!(boosted.prefetch[0].filter, search.filter);
        assert_eq!(boosted.prefetch[0].query, search.query);
        assert_eq!(boosted.prefetch[0].limit, Some(BOOST_CANDIDATES));
        assert_eq!(prefer(search.clone(), &[]), search);
    }

    #[test]
    fn prefer_sections_ranks_both_without_filtering() {
        let (sections, partitions) = (strings(&["course"]), strings(&["course"]));
        let (conditions, boosts) = scope(Scope::Prefer(&sections), Scope::Prefer(&partitions));
        assert_eq!(conditions, []);
        assert_eq!(
            boosts,
            [
                (
                    Condition::matches("sections", "course".to_string()),
                    SECTION_BOOST
                ),
                (
                    Condition::matches("partition", "course".to_string()),
                    PARTITION_BOOST
                ),
            ]
        );
    }

    #[test]
    fn only_docs_pages_filter_on_section() {
        let docs = strings(&["documentation"]);
        assert_eq!(section_scope(&docs), Scope::Only(&docs));
        for other in [
            strings(&["blog"]),
            strings(&["course"]),
            strings(&["articles", "course", "documentation/search-design"]),
            strings(&[]),
        ] {
            assert_eq!(section_scope(&other), Scope::Prefer(&other));
        }
    }

    #[test]
    fn search_parameters_include_partition() {
        let search = actix_web::web::Query::<Search>::from_query(
            "q=movera&section=documentation&partition=develop,deploy,cloud,qdrant",
        )
        .unwrap()
        .into_inner();
        assert_eq!(search.q, "movera");
        assert_eq!(search.section, "documentation");
        assert_eq!(
            search.partition.as_deref(),
            Some("develop,deploy,cloud,qdrant")
        );
    }
}
