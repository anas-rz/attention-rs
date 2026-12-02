//! End-to-end tests for the AutoTransformer AutoML framework & ATDS v1 dataset format
//! across all 5 modalities (text, image, audio, video, multimodal), plus checkpoint save/reload
//! and selective-layer fine-tuning.

use std::path::PathBuf;

use attention_rs::auto::{
    AutoTransformer, ModelSpec, TrainConfig, evaluate_model, load_checkpoint, save_checkpoint,
    train_model,
};
use attention_rs::dataset::{DataManifest, DatasetSplit, Modality};
use candle_core::{DType, Device, Result};
use candle_nn::{VarBuilder, VarMap};

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("attention_rs_auto_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn atds_disk_roundtrip_and_spec_json() -> Result<()> {
    let dir = tmp_dir("atds_rt");
    let split = DatasetSplit::synthetic_text_lm(12, 8, 32)?;
    let mut manifest = DataManifest::new("tiny-text", Modality::Text, "causal_lm");
    manifest.vocab_size = Some(32);
    manifest.save(&dir)?;
    split.save_safetensors(dir.join("train.safetensors"))?;

    let (loaded_manifest, loaded_split) = DatasetSplit::load_from_dir(&dir, "train", &Device::Cpu)?;
    assert_eq!(loaded_manifest.modality, Modality::Text);
    assert_eq!(loaded_split.num_samples, 12);

    // Verify all 9 built-in presets round-trip through JSON cleanly
    for preset in [
        "llama3",
        "deepseek-mla",
        "amazon-ergo",
        "qwen3-next",
        "diff-transformer",
        "vit",
        "audio-ast",
        "video-timesformer",
        "mmdit",
    ] {
        let spec = ModelSpec::preset(preset)?;
        let json = spec.to_json_pretty()?;
        let parsed = ModelSpec::from_json_str(&json)?;
        assert_eq!(parsed.name, spec.name);
        assert_eq!(parsed.modality, spec.modality);
        assert_eq!(parsed.blocks.len(), spec.blocks.len());
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn text_presets_train_save_reload_finetune_and_generate() -> Result<()> {
    let dev = Device::Cpu;
    let dir = tmp_dir("text_lm");

    // Verify multiple diverse attention architectures train cleanly on Text LM
    for preset in [
        "llama3",
        "deepseek-mla",
        "amazon-ergo",
        "qwen3-next",
        "diff-transformer",
    ] {
        let mut spec = ModelSpec::preset(preset)?;
        spec.vocab_size = 32;
        spec.dim = 32;
        for b in &mut spec.blocks {
            b.heads = 2;
            b.kv_heads = b.kv_heads.map(|_| 1);
            b.dim_head = if b.attn == attention_rs::auto::AttnKind::DiffAttn {
                8
            } else {
                16
            };
            b.latent_q = b.latent_q.map(|_| 16);
            b.latent_kv = b.latent_kv.map(|_| 16);
            b.ffn_mult = 2;
        }
        spec.blocks.truncate(2);

        let split = DatasetSplit::synthetic_text_lm(16, 8, 32)?;
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        let model = AutoTransformer::from_spec(spec.clone(), vb)?;
        let cfg = TrainConfig {
            epochs: 6,
            batch_size: 8,
            lr: 1e-2,
            ..Default::default()
        };
        let report = train_model(&model, &vm, &split, &cfg, &dev)?;
        let first = report.epoch_losses[0];
        let last = *report.epoch_losses.last().unwrap();
        assert!(
            last < first,
            "preset {preset}: expected loss to decrease ({first:.4} -> {last:.4})"
        );

        // Save self-describing checkpoint and verify reload + inference + selective fine-tuning
        if preset == "amazon-ergo" {
            let ckpt = dir.join("ergo.safetensors");
            save_checkpoint(&ckpt, &spec, &vm)?;
            let (reloaded, mut ft_vm) = load_checkpoint(&ckpt, DType::F32, &dev)?;
            let ev_orig = evaluate_model(&model, &split, 8, &dev)?;
            let ev_reload = evaluate_model(&reloaded, &split, 8, &dev)?;
            assert!(
                (ev_orig.loss - ev_reload.loss).abs() < 1e-5,
                "reloaded checkpoint mismatch: {} vs {}",
                ev_orig.loss,
                ev_reload.loss
            );

            // Snapshot a frozen stem weight before fine-tuning
            let stem_before = ft_vm
                .data()
                .lock()
                .unwrap()
                .get("stem.embed.weight")
                .unwrap()
                .as_tensor()
                .to_vec2::<f32>()?;

            let ft_cfg = TrainConfig {
                epochs: 3,
                batch_size: 8,
                lr: 5e-3,
                freeze_prefixes: vec!["stem.".into(), "blocks.0.".into()],
                ..Default::default()
            };
            let ft_report = train_model(&reloaded, &ft_vm, &split, &ft_cfg, &dev)?;
            assert!(ft_report.frozen_params > 0);
            assert!(ft_report.trainable_params > 0);

            let stem_after = ft_vm
                .data()
                .lock()
                .unwrap()
                .get("stem.embed.weight")
                .unwrap()
                .as_tensor()
                .to_vec2::<f32>()?;
            assert_eq!(
                stem_before, stem_after,
                "frozen stem weight changed during fine-tuning!"
            );

            // Greedy autoregressive deployment generation
            let generated = reloaded.generate_greedy(&[0, 1, 2, 3], 4, &dev)?;
            assert_eq!(generated.len(), 8);
            let _ = &mut ft_vm;
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn multimodal_vision_audio_video_train_and_eval() -> Result<()> {
    let dev = Device::Cpu;
    let cfg = TrainConfig {
        epochs: 6,
        batch_size: 8,
        lr: 8e-3,
        ..Default::default()
    };

    // 1. Image (ViT)
    let mut vit_spec = ModelSpec::vit_preset();
    vit_spec.dim = 32;
    vit_spec.blocks.truncate(1);
    vit_spec.blocks[0].heads = 2;
    vit_spec.blocks[0].dim_head = 16;
    let img_data = DatasetSplit::synthetic_image_cls(16, 3, 8, 8, 4)?;
    let vm = VarMap::new();
    let vit = AutoTransformer::from_spec(vit_spec, VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
    let rep = train_model(&vit, &vm, &img_data, &cfg, &dev)?;
    assert!(rep.epoch_losses.last().unwrap() < &rep.epoch_losses[0]);
    assert!(evaluate_model(&vit, &img_data, 8, &dev)?.accuracy.unwrap() >= 0.5);

    // 2. Audio (AST)
    let mut ast_spec = ModelSpec::audio_ast_preset();
    ast_spec.dim = 32;
    for b in &mut ast_spec.blocks {
        b.heads = 2;
        b.dim_head = 16;
    }
    let aud_data = DatasetSplit::synthetic_audio_cls(16, 16, 16, 4)?;
    let vm = VarMap::new();
    let ast = AutoTransformer::from_spec(ast_spec, VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
    let rep = train_model(&ast, &vm, &aud_data, &cfg, &dev)?;
    assert!(rep.epoch_losses.last().unwrap() < &rep.epoch_losses[0]);

    // 3. Video (Tubelet + Transformer)
    let mut vid_spec = ModelSpec::video_preset();
    vid_spec.dim = 32;
    vid_spec.blocks.truncate(1);
    vid_spec.blocks[0].heads = 2;
    vid_spec.blocks[0].dim_head = 16;
    let vid_data = DatasetSplit::synthetic_video_cls(16, 2, 3, 8, 8, 4)?;
    let vm = VarMap::new();
    let vid = AutoTransformer::from_spec(vid_spec, VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
    let rep = train_model(&vid, &vm, &vid_data, &cfg, &dev)?;
    assert!(rep.epoch_losses.last().unwrap() < &rep.epoch_losses[0]);

    // 4. Multimodal (MMDiT dual-stream)
    let mut mm_spec = ModelSpec::mmdit_preset();
    mm_spec.dim = 32;
    mm_spec.stream_a_dim = 24;
    mm_spec.stream_b_dim = 32;
    mm_spec.blocks.truncate(1);
    mm_spec.blocks[0].heads = 2;
    mm_spec.blocks[0].dim_head = 16;
    let mm_data = DatasetSplit::synthetic_multimodal_cls(16, 6, 24, 8, 32, 4)?;
    let vm = VarMap::new();
    let mm = AutoTransformer::from_spec(mm_spec, VarBuilder::from_varmap(&vm, DType::F32, &dev))?;
    let rep = train_model(&mm, &vm, &mm_data, &cfg, &dev)?;
    assert!(rep.epoch_losses.last().unwrap() < &rep.epoch_losses[0]);

    Ok(())
}
