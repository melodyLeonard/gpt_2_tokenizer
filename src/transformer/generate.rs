use candle_core::{Device, Result, Tensor};
use rand::RngExt;

pub fn generate(
    model: &crate::transformer::GPTModel,
    prompt_tokens: &[u32],
    max_tokens: usize,
    temperature: f64,
    stop_token: Option<u32>,
    device: &Device,
) -> Result<Vec<u32>> {
    let mut generated = prompt_tokens.to_vec();
    // In GPTModel, self.blocks.len() is equal to num_hidden_layers, which isn't publicly exposed.
    // However, we can initialize a KVCache of size model.blocks.len(). Wait, `blocks` is private.
    // Let's modify GPTModel to have a `new_cache` method or expose `blocks`.
    // Assuming `generate.rs` cannot access `blocks`, I will need to update `model.rs`.
    // I'll leave a placeholder here to fix model.rs next.
    let mut cache = model.new_cache();
    
    // 1. Pre-fill pass: Process the entire prompt at once to fill the KV cache.
    let input_tensor = Tensor::from_vec(prompt_tokens.to_vec(), (1, prompt_tokens.len()), device)?;
    let logits = model.forward(&input_tensor, 0, Some(&mut cache))?;
    
    // Extract the logits for the last token in the sequence
    let (_b_sz, seq_len, _vocab_size) = logits.dims3()?;
    let mut next_token_logits = logits.narrow(1, seq_len - 1, 1)?.squeeze(1)?.squeeze(0)?;
    let mut next_token = sample(&next_token_logits, temperature)?;
    
    if Some(next_token) == stop_token {
        return Ok(generated);
    }
    generated.push(next_token);
    
    // 2. Generation loop: Only feed the single newest token and pass seqlen_offset.
    for i in 0..max_tokens - 1 {
        let input_tensor = Tensor::from_vec(vec![next_token], (1, 1), device)?;
        let logits = model.forward(&input_tensor, prompt_tokens.len() + i, Some(&mut cache))?;
        
        next_token_logits = logits.squeeze(1)?.squeeze(0)?;
        next_token = sample(&next_token_logits, temperature)?;
        
        if Some(next_token) == stop_token {
            break;
        }
        generated.push(next_token);
    }
    
    Ok(generated)
}

fn sample(logits: &Tensor, temperature: f64) -> Result<u32> {
    if temperature <= 0.0 {
        // Use greedy argmax here
        let next_token = logits.argmax(candle_core::D::Minus1)?.to_scalar::<u32>()?;
        return Ok(next_token);
    }
    
    let prs = candle_nn::ops::softmax(&(logits / temperature)?, candle_core::D::Minus1)?;
    let prs_vec = prs.to_vec1::<f32>()?;
    
    // Perform simple multinomial sampling based on the temperature distribution
    let mut rng = rand::rng();
    let r: f32 = rng.random();
    let mut cdf = 0.0;
    
    for (i, &p) in prs_vec.iter().enumerate() {
        cdf += p;
        if r < cdf {
            return Ok(i as u32);
        }
    }
    
    Ok((prs_vec.len() - 1) as u32)
}
