use std::fs;
use std::path::Path;

pub fn download_file(url: &str, file_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    if !Path::new(file_path).exists() {
        println!("Downloading {}...", file_path);
        let response = reqwest::blocking::get(url)?.text()?;
        fs::write(file_path, response)?;
        println!("Downloaded {}.", file_path);
    }
    Ok(())
}

pub fn get_shakespeare() -> Result<String, Box<dyn std::error::Error>> {
    let shakespeare_path = "shakespeare.txt";
    let mut shakespeare = fs::read_to_string(shakespeare_path).unwrap_or_default();
    
    // Clean Shakespeare
    if let Some(start_idx) = shakespeare.find("*** START OF THE PROJECT GUTENBERG EBOOK") {
        if let Some(end_of_line_idx) = shakespeare[start_idx..].find("***\n") {
            shakespeare = shakespeare[start_idx + end_of_line_idx + 4..].to_string();
        }
    }
    if let Some(end_idx) = shakespeare.find("*** END OF THE PROJECT GUTENBERG EBOOK") {
        shakespeare = shakespeare[..end_idx].to_string();
    }
    
    Ok(shakespeare)
}

pub fn get_wikitext() -> Result<String, Box<dyn std::error::Error>> {
    let wikitext_path = "wikitext-2.txt";
    let wikitext_url = "https://raw.githubusercontent.com/pytorch/examples/master/word_language_model/data/wikitext-2/train.txt";
    download_file(wikitext_url, wikitext_path)?;
    
    let wikitext = fs::read_to_string(wikitext_path).unwrap_or_default();
    Ok(wikitext)
}

pub fn load_pretrain_data() -> Result<String, Box<dyn std::error::Error>> {
    let shakespeare = get_shakespeare()?;
    let wikitext = get_wikitext()?;

    println!("Loaded {} bytes of Shakespeare text.", shakespeare.len());
    println!("Loaded {} bytes of WikiText-2 text.", wikitext.len());

    let combined = format!("{}\n\n{}", shakespeare, wikitext);
    println!("Combined corpus size: {} bytes.", combined.len());

    Ok(combined)
}

pub fn prepare_sft_data() -> Result<(), Box<dyn std::error::Error>> {
    let alpaca_path = "alpaca_data.json";
    let sft_target_path = "sft_data.json";

    // Only process if sft_data.json doesn't exist
    if Path::new(sft_target_path).exists() {
        return Ok(());
    }

    let alpaca_url = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json";
    download_file(alpaca_url, alpaca_path)?;

    let alpaca_content = fs::read_to_string(alpaca_path)?;
    let alpaca_json: serde_json::Value = serde_json::from_str(&alpaca_content)?;

    let mut subset = Vec::new();
    if let Some(arr) = alpaca_json.as_array() {
        // Take a subset of 2000 examples
        for item in arr.iter().take(2000) {
            let instruction = item.get("instruction").and_then(|v| v.as_str()).unwrap_or("");
            let input = item.get("input").and_then(|v| v.as_str()).unwrap_or("");
            let output = item.get("output").and_then(|v| v.as_str()).unwrap_or("");

            let combined_instruction = if input.is_empty() {
                instruction.to_string()
            } else {
                format!("{}\n\n{}", instruction, input)
            };

            let qa = serde_json::json!({
                "instruction": combined_instruction,
                "response": output
            });
            subset.push(qa);
        }
    }

    let subset_json = serde_json::to_string_pretty(&subset)?;
    fs::write(sft_target_path, subset_json)?;
    println!("Generated sft_data.json with {} examples from Alpaca.", subset.len());

    Ok(())
}
