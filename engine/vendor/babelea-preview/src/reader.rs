//! The reader contract.
//!
//! The reader is a replaceable component. It receives a serialized pack
//! in token space plus the query, and composes an answer. It makes no
//! retrieval decisions.

use crate::fact::TokenId;

pub trait Reader {
    /// Answer a query from a serialized pack. `pack` is the exact token
    /// sequence produced by `serialize`.
    fn answer(&self, query_tokens: &[TokenId], pack: &[TokenId]) -> String;
}
