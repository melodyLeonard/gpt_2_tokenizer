use super::config::Config;
use super::rope::RoPE;
use candle_core::{Result, Tensor};
use candle_nn::{Linear, Module, VarBuilder, linear_no_bias as linear};

pub struct Attention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
}

impl Attention {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let head_dim = hidden / cfg.num_attention_heads;

        let q_proj: Linear = linear(hidden, cfg.num_attention_heads * head_dim, vb.pp("q_proj"))?;
        let k_proj: Linear = linear(hidden, cfg.num_key_value_heads * head_dim, vb.pp("k_proj"))?;
        let v_proj: Linear = linear(hidden, cfg.num_key_value_heads * head_dim, vb.pp("v_proj"))?;
        let o_proj: Linear = linear(cfg.num_attention_heads * head_dim, hidden, vb.pp("o_proj"))?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            num_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim,
        })
    }

    fn repeat_kv(&self, x: Tensor) -> Result<Tensor> {
        let n_rep = self.num_heads / self.num_kv_heads;
        if n_rep == 1 {
            Ok(x)
        } else {
            let (b_sz, n_kv_head, seq_len, head_dim) = x.dims4()?;
            let x = x
                .unsqueeze(2)?
                .expand((b_sz, n_kv_head, n_rep, seq_len, head_dim))?
                .reshape((b_sz, n_kv_head * n_rep, seq_len, head_dim))?;
            Ok(x)
        }
    }

    pub fn forward(
        &self,
        x: &Tensor,
        rope: &RoPE,
        seqlen_offset: usize,
        mask: Option<&Tensor>,
        cache: &mut Option<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _hidden) = x.dims3()?;

        let q: Tensor = self.q_proj.forward(x)?;
        let k: Tensor = self.k_proj.forward(x)?;
        let v: Tensor = self.v_proj.forward(x)?;

        let q: Tensor = q
            .reshape((b_sz, seq_len, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let mut k: Tensor = k
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;
        let mut v: Tensor = v
            .reshape((b_sz, seq_len, self.num_kv_heads, self.head_dim))?
            .transpose(1, 2)?;

        let q: Tensor = rope.forward(&q, seqlen_offset)?;
        k = rope.forward(&k, seqlen_offset)?;

        // KV Cache Implementation
        if let Some((prev_k, prev_v)) = cache.take() {
            k = Tensor::cat(&[&prev_k, &k], 2)?;
            v = Tensor::cat(&[&prev_v, &v], 2)?;
            *cache = Some((k.clone(), v.clone()));
        } else {
            *cache = Some((k.clone(), v.clone()));
        }

        let k: Tensor = self.repeat_kv(k)?;
        let v: Tensor = self.repeat_kv(v)?;

        let att = (q.contiguous()?.matmul(&k.transpose(2, 3)?.contiguous()?)? / (self.head_dim as f64).sqrt())?;

        let att = match mask {
            Some(m) => att.broadcast_add(m)?,
            None => att,
        };

        let att = candle_nn::ops::softmax(&att, candle_core::D::Minus1)?;
        let out = att.matmul(&v.contiguous()?)?;

        let out: Tensor =
            out.transpose(1, 2)?
                .reshape((b_sz, seq_len, self.num_heads * self.head_dim))?;
        self.o_proj.forward(&out)
    }
}
