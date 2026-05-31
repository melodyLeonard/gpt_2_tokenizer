use candle_core::{Device, Result, Tensor};
use candle_nn::{loss, optim::AdamW, Optimizer, VarMap};
use rand::RngExt;

pub struct Dataset {
    tokens: Vec<u32>,
    seq_len: usize,
}

impl Dataset {
    pub fn new(tokens: Vec<u32>, seq_len: usize) -> Self {
        Self { tokens, seq_len }
    }

    pub fn get_batch(&self, batch_size: usize, device: &Device) -> Result<(Tensor, Tensor)> {
        let mut rng = rand::rng();
        let max_idx = self.tokens.len().saturating_sub(self.seq_len + 1);
        
        let mut inputs = Vec::with_capacity(batch_size * self.seq_len);
        let mut targets = Vec::with_capacity(batch_size * self.seq_len);

        for _ in 0..batch_size {
            let start = rng.random_range(0..max_idx);
            let input_slice = &self.tokens[start..start + self.seq_len];
            let target_slice = &self.tokens[start + 1..start + self.seq_len + 1];
            
            inputs.extend_from_slice(input_slice);
            targets.extend_from_slice(target_slice);
        }

        let input_tensor = Tensor::from_vec(inputs, (batch_size, self.seq_len), device)?;
        let target_tensor = Tensor::from_vec(targets, (batch_size, self.seq_len), device)?;

        Ok((input_tensor, target_tensor))
    }
}

pub fn train_loop(
    model: &crate::transformer::GPTModel,
    varmap: &mut VarMap,
    dataset: &Dataset,
    epochs: usize,
    batch_size: usize,
    device: &Device,
) -> Result<()> {
    let mut opt = AdamW::new_lr(varmap.all_vars(), 0.001)?;
    println!("Starting training for {} iterations...", epochs);
    
    for epoch in 0..epochs {
        let (input_ids, target_ids) = dataset.get_batch(batch_size, device)?;
        
        // Forward pass
        let logits = model.forward(&input_ids, 0)?;
        
        // Compute loss (flattening batch and seq_len for cross entropy)
        let (_b_sz, seq_len, vocab_size) = logits.dims3()?;
        let logits = logits.reshape((_b_sz * seq_len, vocab_size))?;
        let targets = target_ids.flatten_all()?;
        
        let loss = loss::cross_entropy(&logits, &targets)?;
        
        // Backward pass
        opt.backward_step(&loss)?;
        
        if epoch % 10 == 0 || epoch == epochs - 1 {
            let loss_val = loss.to_scalar::<f32>()?;
            println!("Iter {:04} | Loss: {:.4}", epoch, loss_val);
        }
        
        if epoch > 0 && epoch % 100 == 0 {
            varmap.save("shakespeare_model.safetensors").ok();
        }
    }
    
    // Save at the end of training
    varmap.save("shakespeare_model.safetensors").ok();
    Ok(())
}
