//! The sources an API cites for a block of the model's text. Any provider
//! whose API cites writes this facet, so a reader shows citations the same
//! way whichever model wrote the text.

use serde::{Deserialize, Serialize};

use ri::Facet;

/// The passages a text block cites, in the order the API sent them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Citations(pub Vec<Citation>);

impl Facet for Citations {
    const KEY: &'static str = "citations";
}

/// A passage of a web page that a text block cites.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Citation {
    pub cited_text: String,
    pub url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}
