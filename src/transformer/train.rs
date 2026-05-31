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

// I calculate the cosine annealing learning rate with warmup
fn get_lr(epoch: usize, total_epochs: usize) -> f64 {
    let max_lr = 0.001;
    let min_lr = 0.0001;
    let warmup_epochs = 500;
    
    if epoch < warmup_epochs {
        // I apply linear warmup here
        max_lr * (epoch as f64 / warmup_epochs as f64)
    } else {
        // I apply a cosine decay after the warmup phase
        let progress = (epoch - warmup_epochs) as f64 / (total_epochs - warmup_epochs) as f64;
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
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
    let mut opt = AdamW::new_lr(varmap.all_vars(), 0.0)?;
    println!("Starting training for {} iterations...", epochs);
    
    for epoch in 0..epochs {
        // I dynamically adjust the learning rate using Cosine Annealing with Warmup
        let current_lr = get_lr(epoch, epochs);
        opt.set_learning_rate(current_lr);

        let (input_ids, target_ids) = dataset.get_batch(batch_size, device)?;
        
        // I run the forward pass
        let logits = model.forward(&input_ids, 0)?;
        
        // I compute the cross-entropy loss
        let (_b_sz, seq_len, vocab_size) = logits.dims3()?;
        let logits = logits.reshape((_b_sz * seq_len, vocab_size))?;
        let targets = target_ids.flatten_all()?;
        
        let loss = loss::cross_entropy(&logits, &targets)?;
        
        // I run backpropagation to update the weights
        opt.backward_step(&loss)?;
        
        if epoch % 10 == 0 || epoch == epochs - 1 {
            let loss_val = loss.to_scalar::<f32>()?;
            println!("Iter {:04} | LR: {:.6} | Loss: {:.4}", epoch, current_lr, loss_val);
        }

        
        if epoch > 0 && epoch % 100 == 0 {
            varmap.save("shakespeare_model.safetensors").ok();
        }
    }
    
    // Save at the end of training
    varmap.save("shakespeare_model.safetensors").ok();
    Ok(())
}
