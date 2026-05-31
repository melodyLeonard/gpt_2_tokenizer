use super::core::{TokenID, Vocab};
use rustc_hash::FxHashMap;

pub fn encode(
    text: &str,
    vocab: &Vocab,
    merges: &FxHashMap<(TokenID, TokenID), TokenID>,
    special_tokens: &FxHashMap<String, TokenID>,
    pattern: &fancy_regex::Regex,
    unk_token: Option<TokenID>,
) -> Vec<TokenID> {
    let mut all_tokens = Vec::new();

    // 1. Chunk the text using the regex pattern
    let chunks: Vec<&str> = pattern
        .find_iter(text)
        .filter_map(|m| m.ok().map(|mat| mat.as_str()))
        .collect();

    for chunk in chunks {
        if let Some(&special_id) = special_tokens.get(chunk) {
            all_tokens.push(special_id);
            continue;
        }

        // 2. Initial encoding: Convert string to list of byte IDs using the vocabulary
        let mut tokens: Vec<TokenID> = chunk
            .as_bytes()
            .iter()
            .filter_map(|&b| {
                let byte_seq = vec![b];
                vocab.token_to_id.get(&byte_seq).copied().or(unk_token)
            })
            .collect();

        // 3. Iteratively merge
        loop {
            if tokens.len() < 2 {
                break;
            }

            // Find the lowest-rank (earliest) merge available in this chunk
            let mut best_pair_idx: Option<usize> = None;
            let mut best_pair_rank: Option<TokenID> = None; // The resulting ID is also its rank (creation order)

            for i in 0..tokens.len() - 1 {
                let pair = (tokens[i], tokens[i + 1]);
                if let Some(&rank_id) = merges.get(&pair) {
                    match best_pair_rank {
                        None => {
                            best_pair_rank = Some(rank_id);
                            best_pair_idx = Some(i);
                        }
                        Some(current_best_rank) => {
                            if rank_id < current_best_rank {
                                best_pair_rank = Some(rank_id);
                                best_pair_idx = Some(i);
                            }
                        }
                    }
                }
            }

            // If we found a valid merge, apply it and loop again
            if let (Some(idx), Some(new_id)) = (best_pair_idx, best_pair_rank) {
                // Apply the single best merge we found
                tokens[idx] = new_id;
                tokens.remove(idx + 1);
            } else {
                // No more pairs can be merged
                break;
            }
        }

        all_tokens.extend(tokens);
    }

    all_tokens
}
