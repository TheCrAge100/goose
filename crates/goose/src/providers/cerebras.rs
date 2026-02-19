use super::api_client::{ApiClient, AuthMethod};
use super::base::{ConfigKey, ProviderDef, ProviderMetadata};
use super::openai_compatible::OpenAiCompatibleProvider;
use crate::model::ModelConfig;
use anyhow::Result;
use futures::future::BoxFuture;

const CEREBRAS_PROVIDER_NAME: &str = "cerebras";
pub const CEREBRAS_API_HOST: &str = "https://api.cerebras.ai/v1";
pub const CEREBRAS_DEFAULT_MODEL: &str = "llama3.1-8b";
pub const CEREBRAS_KNOWN_MODELS: &[&str] = &[
    "llama3.1-8b",
    "gpt-oss-120b",
    "qwen-3-235b-a22b-instruct-2507",
    "zai-glm-4.7",
];

pub const CEREBRAS_DOC_URL: &str = "https://inference-docs.cerebras.ai";

pub struct CerebrasProvider;

impl ProviderDef for CerebrasProvider {
    type Provider = OpenAiCompatibleProvider;

    fn metadata() -> ProviderMetadata {
        ProviderMetadata::new(
            CEREBRAS_PROVIDER_NAME,
            "Cerebras",
            "Fast inference on Cerebras wafer-scale engines with Llama, Qwen, and other models",
            CEREBRAS_DEFAULT_MODEL,
            CEREBRAS_KNOWN_MODELS.to_vec(),
            CEREBRAS_DOC_URL,
            vec![
                ConfigKey::new("CEREBRAS_API_KEY", true, true, None, true),
                ConfigKey::new(
                    "CEREBRAS_HOST",
                    false,
                    false,
                    Some(CEREBRAS_API_HOST),
                    false,
                ),
            ],
        )
    }

    fn from_env(
        model: ModelConfig,
        _extensions: Vec<crate::config::ExtensionConfig>,
    ) -> BoxFuture<'static, Result<OpenAiCompatibleProvider>> {
        Box::pin(async move {
            let config = crate::config::Config::global();
            let api_key: String = config.get_secret("CEREBRAS_API_KEY")?;
            let host: String = config
                .get_param("CEREBRAS_HOST")
                .unwrap_or_else(|_| CEREBRAS_API_HOST.to_string());

            let api_client = ApiClient::new(host, AuthMethod::BearerToken(api_key))?;

            Ok(OpenAiCompatibleProvider::new(
                CEREBRAS_PROVIDER_NAME.to_string(),
                api_client,
                model,
                String::new(),
            ))
        })
    }
}
