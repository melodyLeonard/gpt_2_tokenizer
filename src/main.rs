mod tokenizer;
pub mod transformer;
pub mod pipeline;
pub mod thirdparty;
mod utils;

use tokenizer::BPETokenizer;
use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use transformer::{
    train::Dataset,
    Config, GPTModel,
};
use pipeline::{data, chat::interactive_chat};

pub mod constants;
use constants::*;

#[macro_use]
mod macros;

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
    let dataset = Dataset::new(all_tokens, SEQ_LEN);

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = GPTModel::new(&config, vb)?;

    let (should_train_pre, should_train_sft) = utils::check_model_exist(&mut varmap);
    
    if should_train_pre {
        utils::run_pre_training(&model, &mut varmap, &dataset, &device)?;
    }

    phase_print!("Phase 3: Supervised Fine-Tuning (SFT)");
    
    if should_train_sft {
        utils::run_sft_training(&model, &mut varmap, &tokenizer, SEQ_LEN, SFT_EPOCHS, SFT_BATCH_SIZE, &device)?;
    }

    // Call interactive chat from pipeline module
    interactive_chat(&model, &tokenizer, &device)?;

    Ok(())
}
