use super::core::{TokenID, Vocab};
use rustc_hash::{FxHashMap, FxHashSet};

struct Word {
    tokens: Vec<TokenID>,
    count: usize,
}

pub fn train(
    text: &str,
    target_vocab_size: usize,
    vocab: &mut Vocab,
    merges: &mut FxHashMap<(TokenID, TokenID), TokenID>,
    pattern: &fancy_regex::Regex,
) {
    // 1. Initial string chunking and frequency counting
    let mut string_counts: FxHashMap<&str, usize> = FxHashMap::default();
    for mat in pattern.find_iter(text).filter_map(|m| m.ok()) {
        *string_counts.entry(mat.as_str()).or_insert(0) += 1;
    }

    // 2. Convert to Words
    let mut words: Vec<Word> = string_counts
        .into_iter()
        .map(|(chunk, count)| {
            let tokens = chunk.as_bytes().iter().map(|&b| b as TokenID).collect();
            Word { tokens, count }
        })
        .collect();

    // 3. Initialize global pair counts and inverse index
    let mut pair_counts: FxHashMap<(TokenID, TokenID), usize> = FxHashMap::default();
    let mut pair_to_words: FxHashMap<(TokenID, TokenID), FxHashSet<usize>> = FxHashMap::default();

    for (word_idx, word) in words.iter().enumerate() {
        if word.tokens.len() > 1 {
            for window in word.tokens.windows(2) {
                let p = (window[0], window[1]);
                *pair_counts.entry(p).or_insert(0) += word.count;
                pair_to_words.entry(p).or_default().insert(word_idx);
            }
        }
    }

    let mut next_id = 256 as TokenID;

    // 4. Main Training Loop
    while vocab.len() < target_vocab_size {
        // Find most frequent pair
        let best_pair = pair_counts
            .iter()
            .filter(|&(_, &count)| count > 0)
            .max_by_key(|&(_, &count)| count)
            .map(|(&pair, _)| pair);

        if let Some((pair_a, pair_b)) = best_pair {
            // Update vocab and merges
            let mut new_token_bytes = vocab.id_to_token[pair_a as usize].clone();
            new_token_bytes.extend(&vocab.id_to_token[pair_b as usize]);

            vocab.insert(new_token_bytes, next_id);
            merges.insert((pair_a, pair_b), next_id);

            // Get words containing this pair
            let word_indices = pair_to_words.remove(&(pair_a, pair_b)).unwrap_or_default();

            for word_idx in word_indices {
                let word = &mut words[word_idx];
                let count = word.count;

                // Remove old pairs from global tracking
                if word.tokens.len() > 1 {
                    for window in word.tokens.windows(2) {
                        let p = (window[0], window[1]);
                        if let Some(c) = pair_counts.get_mut(&p) {
                            *c -= count;
                        }
                        if let Some(set) = pair_to_words.get_mut(&p) {
                            set.remove(&word_idx);
                        }
                    }
                }

                // Apply merge
                word.tokens = apply_single_merge(&word.tokens, pair_a, pair_b, next_id);

                // Add new pairs to global tracking
                if word.tokens.len() > 1 {
                    for window in word.tokens.windows(2) {
                        let p = (window[0], window[1]);
                        *pair_counts.entry(p).or_insert(0) += count;
                        pair_to_words.entry(p).or_default().insert(word_idx);
                    }
                }
            }

            next_id += 1;
        } else {
            break;
        }
    }
}

fn apply_single_merge(
    tokens: &[TokenID],
    pair_a: TokenID,
    pair_b: TokenID,
    merged_id: TokenID,
) -> Vec<TokenID> {
    let mut new_tokens = Vec::with_capacity(tokens.len());
    let mut i = 0;

    while i < tokens.len() {
        if i < tokens.len() - 1 && tokens[i] == pair_a && tokens[i + 1] == pair_b {
            new_tokens.push(merged_id);
            i += 2;
        } else {
            new_tokens.push(tokens[i]);
            i += 1;
        }
    }
    new_tokens
}
