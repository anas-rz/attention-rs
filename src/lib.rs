//! Attention mechanisms in Rust on top of [candle](https://github.com/huggingface/candle),
//! ported from Phil Wang's (lucidrains) PyTorch implementations.
//!
//! Every module implements [`SelfAttention`]: input `(batch, seq, dim)` → output `(batch, seq, dim)`,
//! with an optional `(batch, seq)` `u8` key mask where `1 = keep`.
//!
//! | Module | Paper | lucidrains repo |
//! |---|---|---|
//! | [`mha::Attention`] (MHA / MQA / GQA / MLA, RoPE, ALiBi) | Vaswani 2017, Shazeer 2019, Ainslie 2023 | `x-transformers` |
//! | [`memory_efficient::MemoryEfficientAttention`] | Rabe & Staats 2021 | `memory-efficient-attention-pytorch` |
//! | [`linear::LinearAttention`] | Shen 2018, Katharopoulos 2020 | `linear-attention-transformer` |
//! | [`performer::PerformerAttention`] | Choromanski 2020 | `performer-pytorch` |
//! | [`linformer::LinformerAttention`] | Wang 2020 | `linformer` |
//! | [`nystrom::NystromAttention`] | Xiong 2021 | `nystrom-attention` |
//! | [`local::LocalMHA`] | Beltagy 2020 (sliding window) | `local-attention` |
//! | [`fastformer::Fastformer`] | Wu 2021 | `fast-transformer-pytorch` |
//! | [`memory_compressed::MemoryCompressedAttention`] | Liu 2018 | `memory-compressed-attention` |
//! | [`rela::ReLA`] | Zhang 2021 | `rela-transformer` |
//! | [`axial::AxialAttention`] | Ho 2019 | `axial-attention` |
//! | [`isab::Isab`] | Lee 2019 (Set Transformer) | `isab-pytorch` |
//! | [`bidirectional::BidirectionalCrossAttention`] | — | `bidirectional-cross-attention` |
//! | [`segformer::EfficientSelfAttention`] | Xie 2021 | `segformer-pytorch` |
//! | [`timesformer::DividedSpaceTimeAttention`] | Bertasius 2021 | `TimeSformer-pytorch` |
//! | [`flash::Gau`], [`flash::Flash`] | Hua 2022 | `FLASH-pytorch` |
//! | [`long_short::LongShortAttention`] | Zhu 2021 | `long-short-transformer` |
//! | [`h_transformer::HAttention1D`] | Zhu & Soricut 2021 | `h-transformer-1d` |
//! | [`agent::AgentSelfAttention`] | Han 2023 | `agent-attention-pytorch` |
//! | [`taylor::TaylorSeriesLinearAttn`] | Arora 2024 (Based) | `taylor-series-linear-attention` |
//! | [`infini::InfiniAttention`] | Munkhdalai 2024 | `infini-transformer-pytorch` |
//! | [`perceiver::PerceiverAttention`] | Jaegle 2021 | `perceiver-pytorch` |
//! | [`perceiver_ar::CausalPrefixAttention`] | Hawthorne 2022 | `perceiver-ar-pytorch` |
//! | [`sinkhorn::SinkhornSelfAttention`] | Tay 2020 | `sinkhorn-transformer` |
//! | [`routing::RoutingAttention`] | Roy 2020 | `routing-transformer` |
//! | [`reformer::LshSelfAttention`] | Kitaev 2020 | `reformer-pytorch` |
//! | [`nsa::SparseAttention`] | Yuan 2025 (DeepSeek NSA) | `native-sparse-attention-pytorch` |
//! | [`block_recurrent::BlockRecurrentAttention`] | Hutchins 2022 | `block-recurrent-transformer-pytorch` |
//! | [`alphafold::AxialAttention`], [`alphafold::TriangleMultiplicativeModule`] | Jumper 2021 (AlphaFold2) | `alphafold2-pytorch` |
//! | [`ipa::InvariantPointAttention`] | Jumper 2021 (AlphaFold2) | `invariant-point-attention` |
//! | [`alphafold::EvoformerBlock`] and its parts ([`alphafold::OuterMean`], [`alphafold::PairwiseAttentionBlock`], [`alphafold::MsaAttentionBlock`]) | Jumper 2021 (AlphaFold2) | `alphafold2-pytorch` |
//! | [`ipa::IpaBlock`], [`ipa::IpaTransformer`] | Jumper 2021 (AlphaFold2) | `invariant-point-attention` |
//!
//! Guides, checkpoint loading and the parity log: <https://anas-rz.github.io/attention-rs/>.

pub mod agent;
pub mod alphafold;
#[cfg(feature = "bundle")]
pub mod auto;
pub mod axial;
pub mod backend;
pub mod bidirectional;
pub mod block_recurrent;
#[cfg(feature = "bundle")]
pub mod bundle;
pub mod cache;
#[cfg(feature = "bundle")]
pub mod dataset;
pub mod diff_attn;
pub mod fastformer;
pub mod flash;
pub mod flex;
pub mod gated_delta;
pub mod h_transformer;
pub mod infini;
pub mod ipa;
pub mod isab;
pub mod linear;
pub mod linformer;
pub mod local;
pub mod long_short;
pub mod memory_compressed;
pub mod memory_efficient;
pub mod mha;
pub mod mmdit;
pub mod nsa;
pub mod nystrom;
pub mod paged;
pub mod perceiver;
pub mod perceiver_ar;
pub mod performer;
pub mod positional;
pub mod reformer;
pub mod rela;
pub mod routing;
pub mod segformer;
pub mod sinkhorn;
pub mod taylor;
pub mod timesformer;
pub mod utils;
pub mod varlen;

pub use candle_core::{Result, Tensor};

/// Common interface for self-attention blocks.
pub trait SelfAttention {
    /// `x`: `(b, n, dim)`; `mask`: optional `(b, n)` u8 keep-mask (1 = attend, 0 = ignore).
    fn forward(&self, x: &Tensor, mask: Option<&Tensor>) -> Result<Tensor>;
}

pub mod prelude {
    pub use crate::SelfAttention;
    pub use crate::agent::AgentSelfAttention;
    #[cfg(feature = "bundle")]
    pub use crate::auto::{
        AttnKind, AutoTransformer, BlockSpec, EvalMetrics, FfnKind, ModelSpec, NormKind, TaskKind,
        TrainConfig, TrainReport, evaluate_model, load_checkpoint, save_checkpoint, train_model,
    };
    #[cfg(feature = "bundle")]
    pub use crate::dataset::{ATDS_SCHEMA_VERSION, Batch, DataManifest, DatasetSplit, Modality};
    pub use crate::alphafold::{
        AxialAttention as AlphaFoldAxialAttention, EvoformerBlock, MsaAttentionBlock, OuterMean,
        PairwiseAttentionBlock, TriangleMultiplicativeModule,
    };
    #[cfg(feature = "bundle")]
    pub use crate::auto::{
        AttnKind, AutoTransformer, BlockSpec, EvalMetrics, FfnKind, ModelSpec, NormKind, TaskKind,
        TrainConfig, TrainReport, evaluate_model, load_checkpoint, save_checkpoint, train_model,
    };
    pub use crate::axial::AxialAttention;
    pub use crate::backend::{AttentionBackend, ResolvedBackend, flash_decoding_attention};
    pub use crate::bidirectional::BidirectionalCrossAttention;
    pub use crate::block_recurrent::{BlockRecurrentAttention, BlockRecurrentConfig};
    pub use crate::cache::{
        CachedAttention, KvCache, MlaCache, QuantizedKvCache, RecurrentCache, SlidingWindowCache,
    };
    #[cfg(feature = "bundle")]
    pub use crate::dataset::{ATDS_SCHEMA_VERSION, Batch, DataManifest, DatasetSplit, Modality};
    pub use crate::diff_attn::{DiffAttentionConfig, DifferentialAttention, diff_lambda_init};
    pub use crate::fastformer::Fastformer;
    pub use crate::flash::{Flash, FlashConfig, FlashNorm, Gau};
    pub use crate::flex::{
        AlibiMod, BlockMask, ChainMod, FlexOptions, FnScoreMod, NoopMod, ScoreMod, SoftcapMod,
        TileKind, flex_attention,
    };
    pub use crate::gated_delta::{GatedDeltaCache, GatedDeltaConfig, GatedDeltaNet};
    pub use crate::h_transformer::HAttention1D;
    pub use crate::infini::{InfiniAttention, Memories};
    pub use crate::ipa::{InvariantPointAttention, IpaBlock, IpaConfig, IpaTransformer};
    pub use crate::isab::Isab;
    pub use crate::linear::LinearAttention;
    pub use crate::linformer::LinformerAttention;
    pub use crate::local::{LocalAttentionConfig, LocalMHA};
    pub use crate::long_short::LongShortAttention;
    pub use crate::memory_compressed::MemoryCompressedAttention;
    pub use crate::memory_efficient::MemoryEfficientAttention;
    pub use crate::mha::{Attention, AttentionConfig};
    pub use crate::mmdit::{MmDitAttention, MmDitConfig};
    pub use crate::nsa::{NsaConfig, SparseAttention};
    pub use crate::nystrom::NystromAttention;
    pub use crate::paged::{BlockTable, PagedAttentionOptions, PagedKvPool, paged_attention};
    pub use crate::perceiver::PerceiverAttention;
    pub use crate::perceiver_ar::CausalPrefixAttention;
    pub use crate::performer::PerformerAttention;
    pub use crate::positional::{RopeScaling, RotaryEmbedding, RotaryEmbedding2D, RotaryLayout};
    pub use crate::reformer::{LshConfig, LshSelfAttention};
    pub use crate::rela::ReLA;
    pub use crate::routing::{RoutingAttention, RoutingConfig};
    pub use crate::segformer::EfficientSelfAttention;
    pub use crate::sinkhorn::{SinkhornConfig, SinkhornSelfAttention};
    pub use crate::taylor::{TaylorConfig, TaylorSeriesLinearAttn};
    pub use crate::timesformer::{DividedAxis, DividedSpaceTimeAttention};
    pub use crate::utils::KvRepeatLayout;
    pub use crate::varlen::{
        VarlenOptions, pack_sequences, unpack_sequences, varlen_scaled_dot_product_attention,
    };
}
