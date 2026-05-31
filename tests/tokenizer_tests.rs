use gpt_2_tokenizer::tokenizer::BPETokenizer;

#[test]
fn test_encode_decode_roundtrip() {
    let training_data = "Hello world! This is a test of the tokenizer.";
    let mut tokenizer = BPETokenizer::new();
    tokenizer.train(training_data, 270);

    let test_str = "Hello world! This is a test.";
    let encoded = tokenizer.encode(test_str);
    let decoded = tokenizer.decode(&encoded);

    assert_eq!(test_str, decoded);
}

#[test]
fn test_vocab_size() {
    let training_data = "aaaa bbbb cccc dddd eeee ffff gggg hhhh";
    let mut tokenizer = BPETokenizer::new();

    // Base vocab is 256
    let target_size = 260;
    tokenizer.train(training_data, target_size);

    assert_eq!(tokenizer.vocab.len(), target_size);
}
