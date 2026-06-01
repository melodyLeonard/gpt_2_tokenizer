mod tokenizer;
pub mod transformer;
pub mod pipeline;

use std::path::Path;
use tokenizer::BPETokenizer;
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use transformer::{
    sft_dataset::SFTDataset,
    sft_train::sft_train_loop,
    train::Dataset,
    train::train_loop,
    Config, GPTModel,
};
use pipeline::{data, chat::interactive_chat};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("------- Phase 1: Loading Datasets -------");
    let combined_data = data::load_pretrain_data()?;
    data::prepare_sft_data()?;

    let mut tokenizer = BPETokenizer::new();
    let target_vocab_size = 5000;
    println!("------- Training Tokenizer (Vocab Size: {}) -------", target_vocab_size);
    // Reserve the last 3 slots for our special tokens
    tokenizer.train(&combined_data, target_vocab_size - 3);
    tokenizer.register_special_tokens(&["<|user|>", "<|assistant|>", "<|end|>"]);
    println!("Tokenizer training complete.");

    println!("\n------- Phase 2: Training Tiny Transformer -------");
    let all_tokens = tokenizer.encode(&combined_data);
    println!("Total tokens in corpus: {}", all_tokens.len());
    
    let device = Device::new_metal(0).unwrap_or(Device::Cpu);
    let seq_len = 256;
    let dataset = Dataset::new(all_tokens, seq_len);

    let config = Config {
        vocab_size: target_vocab_size,
        hidden_size: 384,
        intermediate_size: 1536,
        num_hidden_layers: 6,
        num_attention_heads: 6,
        num_key_value_heads: 6,
        max_seq_len: 512,
        ..Default::default()
    };

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = GPTModel::new(&config, vb)?;

    let mut should_train_pre = true;
    if Path::new("shakespeare_model.safetensors").exists() {
        println!("Found existing pre-trained weights, loading them and skipping pre-training...");
        varmap.load("shakespeare_model.safetensors").expect("Failed to load weights");
        should_train_pre = false;
    }
    
    if should_train_pre {
        let epochs = 2000; // Reduced epochs because the dataset is now larger
        let batch_size = 32;
        train_loop(&model, &mut varmap, &dataset, epochs, batch_size, &device)?;
        println!("Transformer pre-training complete.");
    }

    println!("\n------- Phase 3: Supervised Fine-Tuning (SFT) -------");
    let mut should_train_sft = true;
    if Path::new("sft_model.safetensors").exists() {
        println!("Found existing SFT weights, loading them and skipping SFT...");
        varmap.load("sft_model.safetensors").expect("Failed to load SFT weights");
        should_train_sft = false;
    }

    if should_train_sft {
        if Path::new("sft_data.json").exists() {
            let sft_dataset = SFTDataset::new("sft_data.json", &tokenizer, seq_len);
            let sft_epochs = 1000; // Increased to 1000 so the model learns the new data format properly
            let sft_batch_size = 4;
            sft_train_loop(&model, &mut varmap, &sft_dataset, sft_epochs, sft_batch_size, &device)?;
            println!("SFT complete.");
        } else {
            println!("sft_data.json not found, skipping SFT phase.");
        }
    }

    // Call interactive chat from pipeline module
    interactive_chat(&model, &tokenizer, &device)?;

    Ok(())
}
