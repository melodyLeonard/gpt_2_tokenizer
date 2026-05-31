use candle_core::{Device, Result, Tensor};

pub struct RoPE {
    cos: Tensor,
    sin: Tensor,
}

impl RoPE {
    pub fn new(dim: usize, max_seq_len: usize, base: f32, device: &Device) -> Result<Self> {
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1f32 / base.powf(i as f32 / dim as f32))
            .collect();
        let inv_freq_len = inv_freq.len();
        let inv_freq = Tensor::from_vec(inv_freq, (inv_freq_len,), device)?;
        
        let t = Tensor::arange(0u32, max_seq_len as u32, device)?.to_dtype(candle_core::DType::F32)?;
        let freqs = t.unsqueeze(1)?.matmul(&inv_freq.unsqueeze(0)?)?;
        let emb = Tensor::cat(&[&freqs, &freqs], 1)?;
        let cos = emb.cos()?;
        let sin = emb.sin()?;
        
        Ok(Self { cos, sin })
    }

    pub fn forward(&self, x: &Tensor, seqlen_offset: usize) -> Result<Tensor> {
        let (_b_sz, _seq_len, _n_head, _n_embd) = x.dims4()?;
        // x is usually (batch, seq_len, n_head, head_dim)
        // or (batch, n_head, seq_len, head_dim) depending on attention. 
        // We assume (b, h, s, d) for x based on standard candle MHA
        let (_b_sz, _n_head, seq_len, n_embd) = x.dims4()?;
        
        let cos = self.cos.narrow(0, seqlen_offset, seq_len)?;
        let sin = self.sin.narrow(0, seqlen_offset, seq_len)?;
        
        let cos = cos.unsqueeze(0)?.unsqueeze(0)?; // (1, 1, seq_len, dim)
        let sin = sin.unsqueeze(0)?.unsqueeze(0)?;

        let half = n_embd / 2;
        let x1 = x.narrow(3, 0, half)?;
        let x2 = x.narrow(3, half, half)?;
        
        // RoPE rotation: [-x2, x1]
        let rotated_x = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
        
        let out = (x.broadcast_mul(&cos)? + rotated_x.broadcast_mul(&sin)?)?;
        Ok(out)
    }
}
