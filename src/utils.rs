use std::path::Path;
use candle_nn::VarMap;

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
