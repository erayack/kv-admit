use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub type ByteSize = u64;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ModelConfig {
    pub layers: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub dtype_bytes: u64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            layers: 32,
            kv_heads: 8,
            head_dim: 128,
            dtype_bytes: 2,
        }
    }
}

impl ModelConfig {
    pub fn try_new(layers: u64, kv_heads: u64, head_dim: u64, dtype_bytes: u64) -> Result<Self> {
        let model = Self {
            layers,
            kv_heads,
            head_dim,
            dtype_bytes,
        };
        if layers == 0 || kv_heads == 0 || head_dim == 0 || dtype_bytes == 0 {
            bail!("model dimensions must be non-zero");
        }
        model.checked_bytes_per_token()?;
        Ok(model)
    }

    pub fn checked_bytes_per_token(self) -> Result<ByteSize> {
        self.layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(self.kv_heads))
            .and_then(|v| v.checked_mul(self.head_dim))
            .and_then(|v| v.checked_mul(self.dtype_bytes))
            .ok_or_else(|| anyhow::anyhow!("model KV bytes per token overflow u64"))
    }

    pub fn bytes_per_token(self) -> ByteSize {
        self.checked_bytes_per_token()
            .expect("ModelConfig must be validated before simulation")
    }

    pub fn checked_kv_bytes(self, seq_len: u64) -> Result<ByteSize> {
        self.checked_bytes_per_token()?
            .checked_mul(seq_len)
            .ok_or_else(|| anyhow::anyhow!("sequence KV bytes overflow u64"))
    }

    pub fn kv_bytes(self, seq_len: u64) -> ByteSize {
        self.checked_kv_bytes(seq_len)
            .expect("sequence KV bytes must fit u64 for validated simulation options")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_overflowing_model_dimensions_at_boundary() {
        assert!(ModelConfig::try_new(u64::MAX, 2, 2, 2).is_err());
    }

    #[test]
    fn kv_formula_counts_k_and_v_per_layer() {
        let model = ModelConfig {
            layers: 2,
            kv_heads: 3,
            head_dim: 4,
            dtype_bytes: 2,
        };
        assert_eq!(model.bytes_per_token(), 2 * 2 * 3 * 4 * 2);
        assert_eq!(model.kv_bytes(10), 960);
    }
}
