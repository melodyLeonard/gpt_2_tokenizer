mod tokenizer;
pub mod transformer;
pub mod pipeline;
mod utils;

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

const SFT_EPOCHS: usize = 1000;
const SFT_BATCH_SIZE: usize = 4;

macro_rules! phase_print {
    ($($arg:tt)*) => {
        println!("\n------- {} -------", format_args!($($arg)*));
    };
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config_data = std::fs::read_to_string("config.json").expect("Failed to read config.json");
    let config: Config = serde_json::from_str(&config_data).expect("Failed to parse config.json");
    let target_vocab_size = config.vocab_size;

    phase_print!("Phase 1: Loading Datasets");
    let combined_data = data::load_pretrain_data()?;
    data::prepare_sft_data()?;

    let mut tokenizer = BPETokenizer::new();
    phase_print!("Training Tokenizer (Vocab Size: {})", target_vocab_size);
    // Reserve the last 3 slots for our special tokens
    tokenizer.train(&combined_data, target_vocab_size - 3);
    tokenizer.register_special_tokens(&["<|user|>", "<|assistant|>", "<|end|>"]);
    println!("Tokenizer training complete.");

    phase_print!("Phase 2: Training Tiny Transformer");
    let all_tokens = tokenizer.encode(&combined_data);
    println!("Total tokens in corpus: {}", all_tokens.len());
    
    let device = Device::new_metal(0).unwrap_or(Device::Cpu);
    let seq_len = 256;
    let dataset = Dataset::new(all_tokens, seq_len);

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = GPTModel::new(&config, vb)?;

    let (should_train_pre, should_train_sft) = utils::check_model_exist(&mut varmap);
    
    if should_train_pre {
        let epochs = 2000; // Reduced epochs because the dataset is now larger
        let batch_size = 32;
        train_loop(&model, &mut varmap, &dataset, epochs, batch_size, &device)?;
        println!("Transformer pre-training complete.");
    }

    phase_print!("Phase 3: Supervised Fine-Tuning (SFT)");
    
    if should_train_sft {
        if Path::new("sft_data.json").exists() {
            let sft_dataset = SFTDataset::new("sft_data.json", &tokenizer, seq_len);
            sft_train_loop(&model, &mut varmap, &sft_dataset, SFT_EPOCHS, SFT_BATCH_SIZE, &device)?;
            println!("SFT complete.");
        } else {
            println!("sft_data.json not found, skipping SFT phase.");
        }
    }

    // Call interactive chat from pipeline module
    interactive_chat(&model, &tokenizer, &device)?;

    Ok(())
}
