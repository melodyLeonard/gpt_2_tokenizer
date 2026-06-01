# TinyGPT Architecture & Codebase Deep Dive

Welcome to the comprehensive breakdown of the TinyGPT codebase. Building a language model from scratch requires orchestrating several complex mathematical and software engineering components. Below is a detailed explanation of everything we have built together, broken down module by module.

---

## 1. The Entry Point: The Pipeline (`src/main.rs`)
`main.rs` is the conductor of the orchestra. It coordinates the four major phases of a Language Model's lifecycle.

- **Phase 1: Data Loading & Tokenizer Training**: It reads `shakespeare.txt`, cleans out the Gutenberg legal headers, and feeds the raw text to the Tokenizer. It also registers our special structural tokens (`<|user|>`, `<|assistant|>`, `<|end|>`).
- **Phase 2: Pre-Training**: It initializes the Neural Network weights. It looks for a `shakespeare_model.safetensors` file to resume training, and then boots up `train_loop` to teach the model English grammar.
- **Phase 3: Supervised Fine-Tuning (SFT)**: It loads the `sft_data.json` mock dataset to teach the model how to behave like a conversational assistant instead of just a text predictor.
- **Phase 4: Interactive Chat**: It drops into an infinite `loop {}`, waiting for your `stdin` input. It formats your input into ChatML format, encodes it, generates a response, decodes it, and prints it to the console.

---

## 2. The Tokenizer (`src/tokenizer/`)
Language models cannot read text. They can only read numbers (Tokens). We built a custom **Byte-Pair Encoding (BPE)** tokenizer from scratch.

### `train.rs`
The BPE algorithm finds the most common pairs of bytes in the text and merges them into a single new token.
- **`find_iter`**: First, it uses a complex Regular Expression (Regex) to chunk the text into logical pieces (words, punctuation) so we don't accidentally merge a space into the start of a word.
- **`pair_counts`**: It counts how many times every pair of adjacent tokens appears. If `t` and `h` appear together 10,000 times, it merges them into a new token `th`. It loops this process until it hits our target vocabulary size of 5,000.

### `encode.rs` & `decode.rs`
- **`encode`**: Takes a raw `String`, applies the Regex to chunk it, maps the raw characters to their base Byte IDs, and then applies the learned merges to compress the sequence into as few tokens as possible. It also explicitly checks for our `special_tokens` (like `<|user|>`) to bypass BPE.
- **`decode`**: Takes an array of `u32` Token IDs, looks up their underlying byte sequences in the vocabulary, and converts the raw bytes back into a UTF-8 `String`.

---

## 3. The Transformer Engine (`src/transformer/`)
This is the "Brain" of the model. We implemented a modern GPT-4 style architecture.

### `config.rs`
Holds the architectural hyperparameters.
- `hidden_size`: The width of the neural network (384).
- `num_hidden_layers`: The depth of the neural network (6).
- `num_attention_heads`: How many independent "viewpoints" the model uses to look at the text simultaneously.

### `rope.rs` (Rotary Positional Embeddings)
Transformers process all words simultaneously, meaning they naturally have no concept of word order. `RoPE` fixes this.
- Instead of adding a static position number to a word, `RoPE` mathematically rotates the word's embedding vector in complex space based on its position in the sequence (`seqlen_offset`). This is the exact mechanism Llama-3 uses to understand relative word distances.

### `attention.rs` (Grouped-Query Attention & KV-Caching)
This is where the model figures out how words relate to each other.
- **Q, K, V Projections**: Every word projects a Query (what I'm looking for), a Key (what I contain), and a Value (my actual meaning).
- **Grouped-Query Attention**: To save memory, multiple Attention Heads share the same Key and Value weights, reducing the parameter count significantly.
- **Matrix Multiplication**: The formula `Softmax(Q * K^T) * V` allows every word to "attend" to previous words and pull their context into itself.
- **KV-Caching**: During generation, the model saves the `K` and `V` tensors of past words into RAM (`cache: &mut Option<(Tensor, Tensor)>`). When predicting a new word, it mathematically concatenates the new word onto the cached history (`Tensor::cat`), eliminating redundant calculations and achieving blazingly fast $O(N)$ generation.

### `mlp.rs` (SwiGLU Feed-Forward Network)
After a word pulls context from other words via Attention, it passes through the MLP (Multi-Layer Perceptron) to "think" about what that context means.
- Instead of a standard ReLU activation, we use **SwiGLU** (Swish Gated Linear Unit). It multiplies the signal by a mathematically smoothed gate, allowing the network to learn much more complex non-linear representations.

### `model.rs`
- **`TransformerBlock`**: Combines one Attention layer and one MLP layer, wrapped in `RmsNorm` (Root Mean Square Normalization) to keep the numbers from exploding to infinity.
- **`GPTModel`**: Stacks multiple `TransformerBlock`s on top of each other. At the very end, it uses the `lm_head` (Language Modeling Head) to project the hidden state back out into a 5,000-dimensional vector representing the probability of every possible next word in the vocabulary.

---

## 4. The Training Engines
Training is the process of adjusting the weights to minimize mistakes.

### `train.rs` (Pre-Training)
- **`get_lr`**: The Cosine Annealing Learning Rate Scheduler. It starts the learning rate at near-zero (Warmup) to prevent the gradients from exploding, peaks, and then smoothly decays following a cosine curve to allow the model to settle into the perfect mathematical valley.
- **`loss::cross_entropy`**: The network predicts the next word. We compare it to the *actual* next word in Shakespeare. Cross Entropy calculates exactly how mathematically "wrong" the prediction was.
- **`opt.backward_step`**: The AdamW optimizer takes the loss, calculates the calculus derivative (gradient) for every single weight in the network, and adjusts them slightly so the model is more accurate next time.

### `sft_train.rs` & `sft_dataset.rs` (Supervised Fine-Tuning)
- **`sft_dataset`**: Wraps the user's prompt in `<|user|>` and the assistant's answer in `<|assistant|>`. It pads the sequences to identical lengths so they can be processed efficiently in parallel batches on the GPU.
- **`sft_train_loop`**: An identical engine to the pre-training loop, but heavily restricted to a tiny dataset to force the model to adopt a specific persona. 

---

## 5. The Generation Engine (`src/transformer/generate.rs`)
Once the model is trained, we use it to talk.
- **Pre-fill**: It feeds your entire chat prompt into the model in a single massive matrix multiplication to fill the KV-Cache.
- **Autoregressive Loop**: The model outputs a probability distribution (`logits`) for the next word.
- **Sampling (`sample` function)**: We apply `temperature` scaling. If `temperature = 0`, it acts greedily (always picking the #1 most mathematically likely word). If `temperature > 0`, it uses `Multinomial Sampling` (rolling a weighted mathematical dice based on the probabilities). This allows the model to be creative and not output the exact same sentence every time.
- The chosen word is appended to the sequence, and fed back into the model to predict the *next* word, looping infinitely until it hits the max token limit.
