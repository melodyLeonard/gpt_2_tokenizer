use rayon::prelude::*;
use std::collections::HashMap;

pub struct BPETokenizer {
    pub vocab: HashMap<String, usize>,
    pub merges: Vec<(String, String)>,
    pub unk_token: String,
}

impl BPETokenizer {
    pub fn new() -> Self {
        let mut vocab = HashMap::new();

        for b in 0..255u8 {
            let hex_str = format!("<{:02x}>", b);
            vocab.insert(hex_str, b as usize);
        }

        Self {
            vocab,
            merges: Vec::new(),
            unk_token: String::from("<unk>"),
        }
    }

    pub fn train(&mut self, text: &str, target_vocab_size: usize) {
        let mut tokens: Vec<String> = text.bytes().map(|b| format!("<{:02x}>", b)).collect();

        let mut next_id = 256;
        let chnuk_size = 10000;

        while self.vocab.len() < target_vocab_size {
            let pair_counts: HashMap<(String, String), usize> = tokens
                .par_chunks(chnuk_size)
                .enumerate()
                .fold(HashMap::new, |mut local_counts, (_chunk_idx, chunk)| {
                    for window in chunk.windows(2) {
                        let pair = (window[0].clone(), window[1].clone());
                        *local_counts.entry(pair).or_insert(0) += 1;
                    }
                    local_counts
                })
                .reduce(HashMap::new, |mut a, b| {
                    for (pair, count) in b {
                        *a.entry(pair).or_insert(0) += count;
                    }
                    a
                });

            let best_pair = pair_counts
                .into_iter()
                .max_by_key(|&(_, count)| count)
                .map(|(pair, _)| pair);

            if let Some((pair_a, pair_b)) = best_pair {
                let new_token = format!("{}{}", pair_a, pair_b);
                self.vocab.insert(new_token.clone(), next_id);
                self.merges.push((pair_a.clone(), pair_b.clone()));
                next_id += 1;

                tokens = self.apply_single_merge(&tokens, &pair_a, &pair_b, &new_token);
            } else {
                break;
            }
        }
    }

    fn apply_single_merge(
        &self,
        tokens: &[String],
        pair_a: &str,
        pair_b: &str,
        merged: &str,
    ) -> Vec<String> {
        let mut new_tokens = Vec::with_capacity(tokens.len());
        let mut i = 0;

        while i < tokens.len() {
            if i < tokens.len() - 1 && tokens[i] == *pair_a && tokens[i + 1] == *pair_b {
                new_tokens.push(merged.to_string());
                i += 2;
            } else {
                new_tokens.push(tokens[i].clone());
                i += 1;
            }
        }
        new_tokens
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut tokens: Vec<String> = text.bytes().map(|b| format!("<{:02x}>", b)).collect();

        for (pair_a, pair_b) in &self.merges {
            let merged = format!("{}{}", pair_a, pair_b);
            tokens = self.apply_single_merge(&tokens, pair_a, pair_b, &merged);
        }

        tokens
            .into_iter()
            .map(|token| {
                *self
                    .vocab
                    .get(&token)
                    .unwrap_or_else(|| self.vocab.get(&self.unk_token).unwrap_or(&0))
            })
            .collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let id_to_token: HashMap<usize, String> = self
            .vocab
            .iter()
            .map(|(token, id)| (*id, token.clone()))
            .collect();

        let tokens: Vec<String> = ids
            .iter()
            .filter_map(|id| id_to_token.get(id).cloned())
            .collect();

        let merged_hex = tokens.join("");
        self.decode_token(&merged_hex)
    }

    fn decode_token(&self, hex_string: &str) -> String {
        let clean_hex = hex_string.replace("<", "").replace(">", "");
        let bytes: Vec<u8> = (0..clean_hex.len())
            .step_by(2)
            .filter_map(|i| u8::from_str_radix(&clean_hex[i..i + 2], 16).ok())
            .collect();

        String::from_utf8_lossy(&bytes).to_string()
    }
}
