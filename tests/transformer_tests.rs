use candle_core::{DType, Device, Tensor};
use candle_nn::{VarBuilder, VarMap};
use gpt_2_tokenizer::transformer::{Config, GPTModel};

#[test]
fn test_transformer_shapes() -> candle_core::Result<()> {
    let device = Device::Cpu;
    let mut config = Config::default();
    
    // Scale down for fast local testing
    config.hidden_size = 128;
    config.intermediate_size = 512;
    config.num_hidden_layers = 2;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.vocab_size = 1000;
    
    let varmap = VarMap::new();
    let vb = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    
    let model = GPTModel::new(&config, vb)?;
    
    // Batch size 2, Sequence length 10
    let input_ids = Tensor::from_vec(
        vec![
            0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        ],
        (2, 10),
        &device,
    )?;
    
    let logits = model.forward(&input_ids, 0, None)?;
    
    // Check resulting logits shape: (batch_size, seq_len, vocab_size)
    assert_eq!(logits.dims3()?, (2, 10, config.vocab_size));
    
    Ok(())
}
