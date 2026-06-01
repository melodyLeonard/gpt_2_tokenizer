use rustc_hash::FxHashMap;

pub type TokenID = u32;

pub struct Vocab {
    pub token_to_id: FxHashMap<Vec<u8>, TokenID>,
    pub id_to_token: Vec<Vec<u8>>,
}

impl Vocab {
    pub fn new() -> Self {
        let mut vocab: Vocab = Self {
            token_to_id: FxHashMap::default(),
            id_to_token: Vec::new(),
        };

        // Initialize with base bytes (0-255)
        for b in 0..=255u8 {
            let byte_seq: Vec<u8> = vec![b];
            vocab.token_to_id.insert(byte_seq.clone(), b as TokenID);
            vocab.id_to_token.push(byte_seq);
        }

        vocab
    }

    pub fn len(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn insert(&mut self, token: Vec<u8>, id: TokenID) {
        self.token_to_id.insert(token.clone(), id);
        if id as usize >= self.id_to_token.len() {
            self.id_to_token.resize(id as usize + 1, Vec::new());
        }
        self.id_to_token[id as usize] = token;
    }
}
