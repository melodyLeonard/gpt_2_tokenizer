use candle_core::{Device, Result, Tensor};
use candle_nn::{embedding, rms_norm, Embedding, Module, RmsNorm, VarBuilder};
use super::attention::Attention;
use super::config::Config;
use super::mlp::MLP;
use super::rope::RoPE;

pub struct TransformerBlock {
    attention: Attention,
    mlp: MLP,
    attention_norm: RmsNorm,
    mlp_norm: RmsNorm,
}

#[derive(Debug, Clone)]
pub struct KVCache {
    pub blocks: Vec<Option<(Tensor, Tensor)>>,
}

impl KVCache {
    pub fn new(num_hidden_layers: usize) -> Self {
        Self {
            blocks: vec![None; num_hidden_layers],
        }
    }
}

impl TransformerBlock {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let attention = Attention::new(cfg, vb.pp("attn"))?;
        let mlp = MLP::new(cfg, vb.pp("mlp"))?;
        let attention_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("attn_norm"))?;
        let mlp_norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("mlp_norm"))?;

        Ok(Self {
            attention,
            mlp,
            attention_norm,
            mlp_norm,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        rope: &RoPE,
        seqlen_offset: usize,
        mask: Option<&Tensor>,
        cache: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let residual = x;
        let x = self.attention_norm.forward(x)?;
        let x = self.attention.forward(&x, rope, seqlen_offset, mask, cache)?;
        let x = (x + residual)?;

        let residual = &x;
        let x = self.mlp_norm.forward(&x)?;
        let x = self.mlp.forward(&x)?;
        let x = (x + residual)?;

        Ok(x)
    }
}

pub struct GPTModel {
    embed: Embedding,
    blocks: Vec<TransformerBlock>,
    norm: RmsNorm,
    lm_head: candle_nn::Linear,
    rope: RoPE,
    device: Device,
}

impl GPTModel {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let embed = embedding(cfg.vocab_size, cfg.hidden_size, vb.pp("embed"))?;
        let norm = rms_norm(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("norm"))?;
        // No bias for modern lm_head usually
        let lm_head = candle_nn::linear_no_bias(cfg.hidden_size, cfg.vocab_size, vb.pp("lm_head"))?;

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        let vb_blocks = vb.pp("blocks");
        for i in 0..cfg.num_hidden_layers {
            blocks.push(TransformerBlock::new(cfg, vb_blocks.pp(&i.to_string()))?);
        }

        let rope = RoPE::new(
            cfg.hidden_size / cfg.num_attention_heads,
            cfg.max_seq_len,
            cfg.rope_theta,
            vb.device(),
        )?;

        Ok(Self {
            embed,
            blocks,
            norm,
            lm_head,
            rope,
            device: vb.device().clone(),
        })
    }

    fn generate_mask(&self, seq_len: usize) -> Result<Tensor> {
        // Upper triangular mask for causal attention
        let mask: Vec<_> = (0..seq_len)
            .flat_map(|i| (0..seq_len).map(move |j| if j > i { f32::NEG_INFINITY } else { 0f32 }))
            .collect();
        Tensor::from_vec(mask, (seq_len, seq_len), &self.device)
    }

    pub fn forward(&self, input_ids: &Tensor, seqlen_offset: usize, cache: Option<&mut KVCache>) -> Result<Tensor> {
        let (_b_sz, seq_len) = input_ids.dims2()?;
        let mask = if seq_len <= 1 {
            None
        } else {
            Some(self.generate_mask(seq_len)?)
        };

        let mut x = self.embed.forward(input_ids)?;

        match cache {
            Some(c) => {
                for (i, block) in self.blocks.iter().enumerate() {
                    x = block.forward(&x, &self.rope, seqlen_offset, mask.as_ref(), &mut c.blocks[i])?;
                }
            }
            None => {
                for block in &self.blocks {
                    let mut dummy_cache = None;
                    x = block.forward(&x, &self.rope, seqlen_offset, mask.as_ref(), &mut dummy_cache)?;
                }
            }
        }

        let x = self.norm.forward(&x)?;
        self.lm_head.forward(&x)
    }

    pub fn new_cache(&self) -> KVCache {
        KVCache::new(self.blocks.len())
    }
}
