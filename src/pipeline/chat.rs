use candle_core::Device;
use std::io::{self, Write};
use std::time::Instant;

use crate::tokenizer::BPETokenizer;
use crate::transformer::{generate::generate, GPTModel};

pub fn interactive_chat(model: &GPTModel, tokenizer: &BPETokenizer, device: &Device) -> candle_core::Result<()> {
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
        // Lower temperature to CHAT_TEMPERATURE for greedy but slightly varied decoding, max_tokens CHAT_MAX_TOKENS
        let generated_tokens = generate(model, &input_tokens, crate::constants::CHAT_MAX_TOKENS, crate::constants::CHAT_TEMPERATURE, Some(end_token), device)?;
        let gen_duration = start_gen.elapsed();
        
        // Slice off the input prompt to only decode the generated response
        let output_text = tokenizer.decode(&generated_tokens[input_tokens.len()..]);
        
        println!("TinyGPT: {}", output_text);
        println!("(Generated in {:.2?})\n", gen_duration);
    }

    Ok(())
}
