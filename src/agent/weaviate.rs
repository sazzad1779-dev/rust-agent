use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use anyhow::{Context, Result};
use tonic::{
    Request,
    client::Grpc,
    metadata::AsciiMetadataValue,
    transport::{Channel, ClientTlsConfig, Endpoint},
};

#[derive(Clone)]
pub struct Weaviate {
    channel: Channel,
    openai_key: AsciiMetadataValue,
    authorization: Option<AsciiMetadataValue>,
}

impl Weaviate {
    pub fn new(endpoint: &str, openai_key: &str, api_key: Option<&str>) -> Result<Self> {
        let mut connection = Endpoint::from_shared(endpoint.to_owned())?
            .connect_timeout(Duration::from_secs(5))
            .timeout(Duration::from_secs(15));
        if endpoint.starts_with("https://") {
            connection = connection.tls_config(ClientTlsConfig::new().with_native_roots())?;
        }
        let mut openai_key: AsciiMetadataValue = openai_key.parse()?;
        openai_key.set_sensitive(true);
        let authorization = api_key
            .map(|key| {
                let mut value: AsciiMetadataValue = format!("Bearer {key}").parse()?;
                value.set_sensitive(true);
                Ok::<_, anyhow::Error>(value)
            })
            .transpose()?;
        Ok(Self {
            channel: connection.connect_lazy(),
            openai_key,
            authorization,
        })
    }

    pub async fn ranked_ids(
        &self,
        query: &str,
        limit: u32,
        alpha: f32,
        distance: f32,
    ) -> Result<Vec<i32>> {
        let mut request = Request::new(SearchRequest {
            collection: "Product_record".into(),
            properties: Some(PropertiesRequest {
                non_ref_properties: vec!["product_id".into()],
            }),
            metadata: Some(MetadataRequest {
                distance: true,
                score: true,
            }),
            limit,
            hybrid_search: Some(Hybrid {
                query: query.into(),
                alpha,
                fusion_type: 2,
                vector_distance: Some(distance),
            }),
            uses_123_api: true,
            uses_125_api: true,
            uses_127_api: true,
        });
        request
            .metadata_mut()
            .insert("x-openai-api-key", self.openai_key.clone());
        if let Some(auth) = &self.authorization {
            request.metadata_mut().insert("authorization", auth.clone());
        }
        let mut grpc = Grpc::new(self.channel.clone());
        grpc.ready().await.context("Weaviate channel unavailable")?;
        let result: tonic::Response<SearchReply> = grpc
            .unary(
                request,
                http::uri::PathAndQuery::from_static("/weaviate.v1.Weaviate/Search"),
                tonic_prost::ProstCodec::default(),
            )
            .await?;
        let mut seen = HashSet::new();
        Ok(result
            .into_inner()
            .results
            .into_iter()
            .filter_map(product_id)
            .filter(|id| seen.insert(*id))
            .collect())
    }
}

fn product_id(hit: SearchResult) -> Option<i32> {
    let metadata = hit.metadata?;
    if !metadata.score_present || metadata.score < 0.45 || !metadata.score.is_finite() {
        return None;
    }
    let properties = hit.properties?.non_ref_props?;
    i32::try_from(properties.fields.get("product_id")?.int_value?).ok()
}

// Subset of Weaviate v1 Search protobufs used by the existing Python client.
#[derive(Clone, PartialEq, prost::Message)]
struct SearchRequest {
    #[prost(string, tag = "1")]
    collection: String,
    #[prost(message, optional, tag = "20")]
    properties: Option<PropertiesRequest>,
    #[prost(message, optional, tag = "21")]
    metadata: Option<MetadataRequest>,
    #[prost(uint32, tag = "30")]
    limit: u32,
    #[prost(message, optional, tag = "41")]
    hybrid_search: Option<Hybrid>,
    #[prost(bool, tag = "100")]
    uses_123_api: bool,
    #[prost(bool, tag = "101")]
    uses_125_api: bool,
    #[prost(bool, tag = "102")]
    uses_127_api: bool,
}

#[derive(Clone, PartialEq, prost::Message)]
struct Hybrid {
    #[prost(string, tag = "1")]
    query: String,
    #[prost(float, tag = "4")]
    alpha: f32,
    #[prost(int32, tag = "5")]
    fusion_type: i32,
    #[prost(float, optional, tag = "20")]
    vector_distance: Option<f32>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct PropertiesRequest {
    #[prost(string, repeated, tag = "1")]
    non_ref_properties: Vec<String>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct MetadataRequest {
    #[prost(bool, tag = "5")]
    distance: bool,
    #[prost(bool, tag = "7")]
    score: bool,
}

#[derive(Clone, PartialEq, prost::Message)]
struct SearchReply {
    #[prost(message, repeated, tag = "2")]
    results: Vec<SearchResult>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct SearchResult {
    #[prost(message, optional, tag = "1")]
    properties: Option<PropertiesResult>,
    #[prost(message, optional, tag = "2")]
    metadata: Option<MetadataResult>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct PropertiesResult {
    #[prost(message, optional, tag = "11")]
    non_ref_props: Option<Properties>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct Properties {
    #[prost(map = "string, message", tag = "1")]
    fields: HashMap<String, PropertyValue>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct PropertyValue {
    #[prost(int64, optional, tag = "8")]
    int_value: Option<i64>,
}

#[derive(Clone, PartialEq, prost::Message)]
struct MetadataResult {
    #[prost(float, tag = "11")]
    score: f32,
    #[prost(bool, tag = "12")]
    score_present: bool,
}
