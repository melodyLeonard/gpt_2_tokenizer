use candle_core::{Device, Result, Tensor};
use rand::RngExt;

pub fn generate(
    model: &crate::transformer::GPTModel,
    prompt_tokens: &[u32],
    max_tokens: usize,
    temperature: f64,
    device: &Device,
) -> Result<Vec<u32>> {
    let mut generated = prompt_tokens.to_vec();
    
    for _ in 0..max_tokens {
        let input_tensor = Tensor::from_vec(generated.clone(), (1, generated.len()), device)?;
        let logits = model.forward(&input_tensor, 0)?;
        
        // I extract the logits for the last token in the sequence
        let (_b_sz, seq_len, _vocab_size) = logits.dims3()?;
        let next_token_logits = logits.narrow(1, seq_len - 1, 1)?.squeeze(1)?.squeeze(0)?;
        
        let next_token = sample(&next_token_logits, temperature)?;
        generated.push(next_token);
    }
    
    Ok(generated)
}

fn sample(logits: &Tensor, temperature: f64) -> Result<u32> {
    if temperature <= 0.0 {
        // I use greedy argmax here
        let next_token = logits.argmax(candle_core::D::Minus1)?.to_scalar::<u32>()?;
        return Ok(next_token);
    }
    
    let prs = candle_nn::ops::softmax(&(logits / temperature)?, candle_core::D::Minus1)?;
    let prs_vec = prs.to_vec1::<f32>()?;
    
    // I perform simple multinomial sampling based on the temperature distribution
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
