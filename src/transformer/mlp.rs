use candle_core::{Result, Tensor};
use candle_nn::{linear_no_bias as linear, Linear, Module, VarBuilder};
use super::config::Config;

pub struct MLP {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl MLP {
    pub fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let hidden = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        
        let gate_proj = linear(hidden, inter, vb.pp("gate_proj"))?;
        let up_proj = linear(hidden, inter, vb.pp("up_proj"))?;
        let down_proj = linear(inter, hidden, vb.pp("down_proj"))?;
        
        Ok(Self {
            gate_proj,
            up_proj,
            down_proj,
        })
    }
}

impl Module for MLP {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // SwiGLU: (x * W_up) * Swish(x * W_gate) * W_down
        let gate = self.gate_proj.forward(x)?;
        let gate = candle_nn::ops::silu(&gate)?;
        let up = self.up_proj.forward(x)?;
        
        let out = (&gate * &up)?;
        self.down_proj.forward(&out)
    }
}
