use candle_core::{Device, Result};
use candle_nn::{optim::AdamW, Optimizer, VarMap};
use crate::transformer::sft_dataset::SFTDataset;

// Calculate the cosine annealing learning rate with warmup
fn get_lr(epoch: usize, total_epochs: usize) -> f64 {
    let max_lr = 0.001; // Increased learning rate to force the model to adopt the new persona
    let min_lr = 0.00001;
    let warmup_epochs = 50;
    
    if epoch < warmup_epochs {
        // Apply linear warmup here
        max_lr * (epoch as f64 / warmup_epochs as f64)
    } else {
        // Apply a cosine decay after the warmup phase
        let progress = (epoch - warmup_epochs) as f64 / (total_epochs - warmup_epochs) as f64;
        min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
    }
}

fn cross_entropy_masked(inp: &candle_core::Tensor, target: &candle_core::Tensor, mask: &candle_core::Tensor) -> Result<candle_core::Tensor> {
    let inp = candle_nn::ops::log_softmax(inp, 1)?;
    let gathered = inp.gather(&target.unsqueeze(1)?, 1)?.squeeze(1)?;
    let masked = (gathered * mask)?;
    
    let sum_loss = masked.sum_all()?;
    let num_valid = mask.sum_all()?;
    
    // Return the negative mean loss over valid tokens
    (sum_loss / num_valid)?.affine(-1.0, 0.0)
}

pub fn sft_train_loop(
    model: &crate::transformer::GPTModel,
    varmap: &mut VarMap,
    dataset: &SFTDataset,
    epochs: usize,
    batch_size: usize,
    device: &Device,
) -> Result<()> {
    let mut opt = AdamW::new_lr(varmap.all_vars(), 0.0)?;
    println!("Starting Supervised Fine-Tuning for {} iterations...", epochs);
    
    for epoch in 0..epochs {
        // Dynamically adjust the learning rate using Cosine Annealing with Warmup
        let current_lr = get_lr(epoch, epochs);
        opt.set_learning_rate(current_lr);

        let (input_ids, target_ids, _masks) = dataset.get_batch(batch_size, device)?;
        
        // Run the forward pass
        let logits = model.forward(&input_ids, 0, None)?;
        
        // Compute the cross-entropy loss
        let (_b_sz, seq_len, vocab_size) = logits.dims3()?;
        let logits = logits.reshape((_b_sz * seq_len, vocab_size))?;
        let targets = target_ids.flatten_all()?;
        let flat_masks = _masks.flatten_all()?;
        
        // Use custom masked loss so we only penalize the model on the assistant's response
        let loss = cross_entropy_masked(&logits, &targets, &flat_masks)?;
        
        // Run backpropagation to update the weights
        opt.backward_step(&loss)?;
        
        if epoch % 10 == 0 || epoch == epochs - 1 {
            let loss_val = loss.to_scalar::<f32>()?;
            println!("SFT Iter {:04} | LR: {:.6} | Loss: {:.4}", epoch, current_lr, loss_val);
        }
        
        if epoch > 0 && epoch % 100 == 0 {
            varmap.save("sft_model.safetensors").ok();
        }
    }
    
    // Save at the end of training
    varmap.save("sft_model.safetensors").ok();
    Ok(())
}
