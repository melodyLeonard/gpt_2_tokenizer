use std::path::Path;
use candle_nn::VarMap;
use candle_core::Device;
use crate::transformer::{GPTModel, train::Dataset, sft_dataset::SFTDataset};
use crate::tokenizer::BPETokenizer;

pub fn check_model_exist(varmap: &mut VarMap) -> (bool, bool) {
    let mut should_train_pre = true;
    let mut should_train_sft = true;

    if Path::new("shakespeare_model.safetensors").exists() {
        println!("Found existing pre-trained weights, loading them and skipping pre-training...");
        varmap.load("shakespeare_model.safetensors").expect("Failed to load weights");
        should_train_pre = false;
    }

    if Path::new("sft_model.safetensors").exists() {
        println!("Found existing SFT weights, loading them and skipping SFT...");
        varmap.load("sft_model.safetensors").expect("Failed to load SFT weights");
        should_train_sft = false;
    }

    (should_train_pre, should_train_sft)
}

pub fn run_pre_training(
    model: &GPTModel,
    varmap: &mut VarMap,
    dataset: &Dataset,
    device: &Device,
) -> Result<(), Box<dyn std::error::Error>> {
    let epochs = 2000; // Reduced epochs because the dataset is now larger
    let batch_size = 32;
    crate::transformer::train::train_loop(model, varmap, dataset, epochs, batch_size, device)?;
    println!("Transformer pre-training complete.");
    Ok(())
}

pub fn run_sft_training(
    model: &GPTModel,
    varmap: &mut VarMap,
    tokenizer: &BPETokenizer,
    seq_len: usize,
    sft_epochs: usize,
    sft_batch_size: usize,
    device: &Device,
) -> Result<(), Box<dyn std::error::Error>> {
    if Path::new("sft_data.json").exists() {
        let sft_dataset = SFTDataset::new("sft_data.json", tokenizer, seq_len);
        crate::transformer::sft_train::sft_train_loop(model, varmap, &sft_dataset, sft_epochs, sft_batch_size, device)?;
        println!("SFT complete.");
    } else {
        println!("sft_data.json not found, skipping SFT phase.");
    }
    Ok(())
}
