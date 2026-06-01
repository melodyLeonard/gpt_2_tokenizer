use candle_core::{Device, Result, Tensor};
use serde::Deserialize;
use std::fs;
use rand::RngExt;

#[derive(Deserialize)]
struct QAPair {
    instruction: String,
    response: String,
}

pub struct SFTDataset {
    pub input_ids: Vec<Vec<u32>>,
    pub target_ids: Vec<Vec<u32>>,
    pub loss_masks: Vec<Vec<f32>>,
    seq_len: usize,
}

impl SFTDataset {
    pub fn new(file_path: &str, tokenizer: &crate::tokenizer::BPETokenizer, seq_len: usize) -> Self {
        let data = fs::read_to_string(file_path).expect("Unable to read SFT data");
        let pairs: Vec<QAPair> = serde_json::from_str(&data).expect("Invalid JSON");

        let mut all_input_ids = Vec::new();
        let mut all_target_ids = Vec::new();
        let mut all_loss_masks = Vec::new();

        let user_token = tokenizer.encode("<|user|>")[0];
        let asst_token = tokenizer.encode("<|assistant|>")[0];
        let end_token = tokenizer.encode("<|end|>")[0];

        for pair in pairs {
            let mut sequence = Vec::new();
            let mut mask = Vec::new();

            // <|user|> Instruction <|end|> <|assistant|>
            sequence.push(user_token);
            mask.push(0.0f32);

            let instruction_tokens = tokenizer.encode(&pair.instruction);
            sequence.extend(&instruction_tokens);
            mask.extend(vec![0.0f32; instruction_tokens.len()]);

            sequence.push(end_token);
            mask.push(0.0f32);

            sequence.push(asst_token);
            mask.push(0.0f32);

            // Response <|end|>
            let response_tokens = tokenizer.encode(&pair.response);
            sequence.extend(&response_tokens);
            mask.extend(vec![1.0f32; response_tokens.len()]);

            sequence.push(end_token);
            mask.push(1.0f32);

            // Pad or truncate
            if sequence.len() > seq_len + 1 {
                sequence.truncate(seq_len + 1);
                mask.truncate(seq_len + 1);
            } else {
                while sequence.len() < seq_len + 1 {
                    sequence.push(end_token);
                    mask.push(0.0);
                }
            }

            let input_slice = sequence[0..seq_len].to_vec();
            let target_slice = sequence[1..seq_len + 1].to_vec();
            
            // Mask needs to align with targets
            let mask_slice = mask[1..seq_len + 1].to_vec();

            all_input_ids.push(input_slice);
            all_target_ids.push(target_slice);
            all_loss_masks.push(mask_slice);
        }

        Self {
            input_ids: all_input_ids,
            target_ids: all_target_ids,
            loss_masks: all_loss_masks,
            seq_len,
        }
    }

    pub fn get_batch(&self, batch_size: usize, device: &Device) -> Result<(Tensor, Tensor, Tensor)> {
        let mut rng = rand::rng();
        
        let mut batch_inputs: Vec<u32> = Vec::with_capacity(batch_size * self.seq_len);
        let mut batch_targets: Vec<u32> = Vec::with_capacity(batch_size * self.seq_len);
        let mut batch_masks: Vec<f32> = Vec::with_capacity(batch_size * self.seq_len);

        for _ in 0..batch_size {
            let idx = rng.random_range(0..self.input_ids.len());
            batch_inputs.extend(&self.input_ids[idx]);
            batch_targets.extend(&self.target_ids[idx]);
            batch_masks.extend(&self.loss_masks[idx]);
        }

        let input_tensor = Tensor::from_vec(batch_inputs, (batch_size, self.seq_len), device)?;
        let target_tensor = Tensor::from_vec(batch_targets, (batch_size, self.seq_len), device)?;
        let mask_tensor = Tensor::from_vec(batch_masks, (batch_size, self.seq_len), device)?;

        Ok((input_tensor, target_tensor, mask_tensor))
    }
}
