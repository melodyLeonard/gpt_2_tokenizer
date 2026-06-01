mod tokenizer;
pub mod transformer;

use std::fs;
use std::io::{self, Write};
use std::time::Instant;
use tokenizer::BPETokenizer;

use candle_core::{DType, Device};
use candle_nn::{VarBuilder, VarMap};
use transformer::{
    generate::generate,
    sft_dataset::SFTDataset,
    sft_train::sft_train_loop,
    train::Dataset,
    train::train_loop,
    Config, GPTModel,
};

fn main() -> candle_core::Result<()> {
    let file_path = "shakespeare.txt";
    
    println!("------- Phase 1: Loading Dataset -------");
    let mut training_data = match fs::read_to_string(file_path) {
        Ok(data) => data,
        Err(_) => {
            println!("Could not load {}. Please ensure it is downloaded.", file_path);
            return Ok(());
        }
    };

    // Clean the Gutenberg headers and footers from the dataset here.
    if let Some(start_idx) = training_data.find("*** START OF THE PROJECT GUTENBERG EBOOK") {
        if let Some(end_of_line_idx) = training_data[start_idx..].find("***\n") {
            training_data = training_data[start_idx + end_of_line_idx + 4..].to_string();
        }
    }
    if let Some(end_idx) = training_data.find("*** END OF THE PROJECT GUTENBERG EBOOK") {
        training_data = training_data[..end_idx].to_string();
    }
    
    println!("Loaded {} bytes of clean Shakespeare text.", training_data.len());

    let mut tokenizer = BPETokenizer::new();
    let target_vocab_size = 5000;
    println!("------- Training Tokenizer (Vocab Size: {}) -------", target_vocab_size);
    // Reserve the last 3 slots for our special tokens so they fit perfectly within the 5000 limit
    tokenizer.train(&training_data, target_vocab_size - 3);
    tokenizer.register_special_tokens(&["<|user|>", "<|assistant|>", "<|end|>"]);
    println!("Tokenizer training complete.");

    println!("\n------- Phase 2: Training Tiny Transformer -------");
    let all_tokens = tokenizer.encode(&training_data);
    println!("Total tokens in corpus: {}", all_tokens.len());
    
    let device = Device::new_metal(0).unwrap_or(Device::Cpu);
    let seq_len = 256;
    let dataset = Dataset::new(all_tokens, seq_len);

    let mut config = Config::default();
    config.vocab_size = target_vocab_size;
    config.hidden_size = 384;
    config.intermediate_size = 1536;
    config.num_hidden_layers = 6;
    config.num_attention_heads = 6;
    config.num_key_value_heads = 6;
    config.max_seq_len = 512;

    let mut varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let model = GPTModel::new(&config, vb)?;

    let mut should_train_pre = true;
    if std::path::Path::new("shakespeare_model.safetensors").exists() {
        println!("Found existing pre-trained weights, loading them and skipping pre-training...");
        varmap.load("shakespeare_model.safetensors").expect("Failed to load weights");
        should_train_pre = false;
    }
    
    if should_train_pre {
        // Train for 5000 epochs to learn grammar
        let epochs = 5000;
        let batch_size = 32;
        train_loop(&model, &mut varmap, &dataset, epochs, batch_size, &device)?;
        println!("Transformer pre-training complete.");
    }

    println!("\n------- Phase 3: Supervised Fine-Tuning (SFT) -------");
    let mut should_train_sft = true;
    if std::path::Path::new("sft_model.safetensors").exists() {
        println!("Found existing SFT weights, loading them and skipping SFT...");
        varmap.load("sft_model.safetensors").expect("Failed to load SFT weights");
        should_train_sft = false;
    }

    if should_train_sft {
        if std::path::Path::new("sft_data.json").exists() {
            let sft_dataset = SFTDataset::new("sft_data.json", &tokenizer, seq_len);
            let sft_epochs = 1000;
            let sft_batch_size = 4;
            sft_train_loop(&model, &mut varmap, &sft_dataset, sft_epochs, sft_batch_size, &device)?;
            println!("SFT complete.");
        } else {
            println!("sft_data.json not found, skipping SFT phase.");
        }
    }

    println!("\n------- Phase 4: Interactive Assistant Chat -------");
    println!("Type your message and press Enter to chat. Type 'quit' to exit.");
    
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!("> ");
        stdout.flush().unwrap();
        
        let mut input = String::new();
        stdin.read_line(&mut input).unwrap();
        let input = input.trim();
        
        if input.eq_ignore_ascii_case("quit") {
            break;
        }
        if input.is_empty() {
            continue;
        }

        let user_token = tokenizer.encode("<|user|>")[0];
        let asst_token = tokenizer.encode("<|assistant|>")[0];
        let end_token = tokenizer.encode("<|end|>")[0];
        
        let mut input_tokens = vec![user_token];
        input_tokens.extend(tokenizer.encode(input));
        input_tokens.push(end_token);
        input_tokens.push(asst_token);
        
        let start_gen = Instant::now();
        let generated_tokens = generate(&model, &input_tokens, 200, 0.1, Some(end_token), &device)?;
        let gen_duration = start_gen.elapsed();
        
        // Slice off the input prompt to only decode the generated response
        let output_text = tokenizer.decode(&generated_tokens[input_tokens.len()..]);
        
        println!("Shakespeare: {}", output_text);
        println!("(Generated in {:.2?})\n", gen_duration);
    }

    Ok(())
}
