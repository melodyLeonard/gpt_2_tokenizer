# 🚀 TinyGPT: A High-Performance Rust Transformer

Welcome to TinyGPT! I built this project to serve as an ultra-fast, highly optimized GPT-4 style architecture written completely in pure Rust using the `candle` machine learning framework. 

This repository isn't just a toy—it utilizes true enterprise-grade deep learning techniques. 

## 🧠 What's Inside?
- **GPT-4 Architecture**: I implemented Grouped-Query Attention (GQA), Rotary Positional Embeddings (RoPE), SwiGLU activations, and RMSNorm instead of standard LayerNorm.
- **Custom BPE Tokenizer**: I wrote a blazing fast Byte-Pair Encoding tokenizer completely from scratch.
- **Metal GPU Acceleration**: I hooked up Apple's `Metal` API so the matrix multiplications can run blisteringly fast on Apple Silicon.
- **Enterprise Training Pipeline**: I included a custom Cosine Annealing Learning Rate Scheduler with Warmup, and periodic checkpointing so you never lose your weights!

## 🎭 The Shakespeare Challenge
By default, I set up this repository to train on the complete works of William Shakespeare. It starts from a completely blank brain, reads the dataset, and learns English grammar and Shakespearean style purely through backpropagation.

## 🛠️ How to Run
First, ensure you have downloaded `shakespeare.txt` (from Project Gutenberg) into the root of this project.

Then, just run:
```bash
cargo run --release
```

The app will:
1. Automatically clean the Gutenberg legal text out of the dataset.
2. Train the BPE Tokenizer to 5,000 vocab size in under 2 seconds.
3. Automatically load any previous weights (or start fresh) and begin a 5,000-epoch training loop on your GPU!
4. Boot into a live CLI where you can chat with your newly trained poet.

Enjoy training your own miniature Shakespeare!
