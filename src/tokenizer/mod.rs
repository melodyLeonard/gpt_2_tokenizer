mod core;
mod decode;
mod encode;
mod train;
pub mod utils;

pub use self::core::{TokenID, Vocab};
use fancy_regex::Regex;
use rustc_hash::FxHashMap;

pub struct BPETokenizer {
    pub vocab: Vocab,
    pub merges: FxHashMap<(TokenID, TokenID), TokenID>,
    pattern: Regex,
}

impl BPETokenizer {
    pub fn new() -> Self {
        Self {
            vocab: Vocab::new(),
            merges: FxHashMap::default(),
            pattern: utils::gpt4_regex(),
        }
    }

    pub fn train(&mut self, text: &str, target_vocab_size: usize) {
        train::train(
            text,
            target_vocab_size,
            &mut self.vocab,
            &mut self.merges,
            &self.pattern,
        );
    }

    pub fn encode(&self, text: &str) -> Vec<TokenID> {
        encode::encode(text, &self.vocab, &self.merges, &self.pattern, None)
    }

    pub fn decode(&self, ids: &[TokenID]) -> String {
        decode::decode(ids, &self.vocab)
    }
}
