use super::core::{TokenID, Vocab};

pub fn decode(ids: &[TokenID], vocab: &Vocab) -> String {
    let mut bytes = Vec::new();

    for &id in ids {
        if let Some(token_bytes) = vocab.id_to_token.get(id as usize) {
            bytes.extend_from_slice(token_bytes);
        } else {
            // Push the Unicode Replacement Character for invalid/unknown IDs
            bytes.extend_from_slice("\u{FFFD}".as_bytes());
        }
    }

    String::from_utf8_lossy(&bytes).into_owned()
}
