mod tokenizer;

use tokenizer::BPETokenizer;

fn main() {
    let training_data = "To be or not to be, that is the question. Romeo and Juliet.";

    let mut tokenizer = BPETokenizer::new();

    println!("------- Training Tokenizer -------");

    tokenizer.train(training_data, 270);

    println!(
        "Training complete. Vocabulary size is now: {}\n",
        tokenizer.vocab.len()
    );

    let test_text = "To be";
    println!("------ Testing Encoding ------");
    println!("Original Text: '{}'", test_text);

    let encoded_ids = tokenizer.encode(test_text);
    println!("Encoded Token IDs: {:?}", encoded_ids);

    println!("\n------ Testing Decoding -----");
    let decoded_text = tokenizer.decode(&encoded_ids);
    println!("Decoded Text: '{}'", decoded_text);
}
