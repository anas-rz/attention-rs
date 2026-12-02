//! AutoTransformer CLI — build, train, test, fine-tune, save, and deploy attention models in Rust.
//!
//! Examples:
//! ```sh
//! # 1. Export a preset blueprint (or download spec.json from the visual Studio)
//! cargo run --release --example auto_transformer -- init --preset amazon-ergo --out spec.json
//!
//! # 2. Generate a standardized ATDS v1 dataset (or prepare real data with python/auto_transformer/prepare_data.py)
//! cargo run --release --example auto_transformer -- synth-data --modality text --out data/
//!
//! # 3. Train & save self-describing .safetensors checkpoint
//! cargo run --release --example auto_transformer -- train --spec spec.json --data data/ --epochs 8 --out model.safetensors
//!
//! # 4. Evaluate on test split
//! cargo run --release --example auto_transformer -- eval --checkpoint model.safetensors --data data/ --split test
//!
//! # 5. Fine-tune with frozen early blocks
//! cargo run --release --example auto_transformer -- finetune --checkpoint model.safetensors --data data/ --freeze-blocks 2 --epochs 4 --out model_ft.safetensors
//!
//! # 6. Deploy / run inference directly from the saved .safetensors file
//! cargo run --release --example auto_transformer -- infer --checkpoint model_ft.safetensors --prompt 1,2,3,4 --steps 8
//! ```

use std::env;

use attention_rs::auto::{
    AutoTransformer, ModelSpec, TaskKind, TrainConfig, evaluate_model, load_checkpoint,
    save_checkpoint, train_model,
};
use attention_rs::dataset::{DataManifest, DatasetSplit, Modality};
use candle_core::{DType, Device, Result, bail};
use candle_nn::{VarBuilder, VarMap};

fn pick_device(want_cuda: bool) -> Result<Device> {
    if want_cuda {
        #[cfg(feature = "cuda")]
        return Device::new_cuda(0);
        #[cfg(not(feature = "cuda"))]
        bail!("--cuda requested, rebuild with `--features cuda` (or `--features flash-attn`)");
    }
    #[cfg(feature = "metal")]
    if let Ok(d) = Device::new_metal(0) {
        return Ok(d);
    }
    Ok(Device::Cpu)
}

fn flag<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].as_str())
}

fn has_flag(args: &[String], key: &str) -> bool {
    args.iter().any(|a| a == key)
}

fn main() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    let dev = pick_device(has_flag(&args, "--cuda"))?;

    match cmd {
        "init" => {
            let preset = flag(&args, "--preset").unwrap_or("llama3");
            let out = flag(&args, "--out").unwrap_or("spec.json");
            let spec = ModelSpec::preset(preset)?;
            spec.save(out)?;
            println!(
                "Wrote AutoTransformer spec '{}' ({}, {}, {} blocks) -> {}",
                spec.name,
                spec.modality.as_str(),
                spec.task.as_str(),
                spec.blocks.len(),
                out
            );
        }
        "synth-data" => {
            let modality = Modality::parse(flag(&args, "--modality").unwrap_or("text"))?;
            let out = flag(&args, "--out").unwrap_or("atds_data");
            let (task, train, test, num_classes, vocab_size) = match modality {
                Modality::Text => (
                    "causal_lm",
                    DatasetSplit::synthetic_text_lm(64, 16, 256)?,
                    DatasetSplit::synthetic_text_lm(16, 16, 256)?,
                    None,
                    Some(256),
                ),
                Modality::Image => (
                    "classification",
                    DatasetSplit::synthetic_image_cls(64, 3, 16, 16, 4)?,
                    DatasetSplit::synthetic_image_cls(16, 3, 16, 16, 4)?,
                    Some(4),
                    None,
                ),
                Modality::Audio => (
                    "classification",
                    DatasetSplit::synthetic_audio_cls(64, 32, 16, 4)?,
                    DatasetSplit::synthetic_audio_cls(16, 32, 16, 4)?,
                    Some(4),
                    None,
                ),
                Modality::Video => (
                    "classification",
                    DatasetSplit::synthetic_video_cls(48, 4, 3, 8, 8, 4)?,
                    DatasetSplit::synthetic_video_cls(16, 4, 3, 8, 8, 4)?,
                    Some(4),
                    None,
                ),
                Modality::Multimodal => (
                    "classification",
                    DatasetSplit::synthetic_multimodal_cls(64, 8, 48, 12, 64, 4)?,
                    DatasetSplit::synthetic_multimodal_cls(16, 8, 48, 12, 64, 4)?,
                    Some(4),
                    None,
                ),
            };
            let mut manifest =
                DataManifest::new(format!("synthetic-{}", modality.as_str()), modality, task);
            manifest.num_classes = num_classes;
            manifest.vocab_size = vocab_size;
            manifest
                .splits
                .insert("test".into(), "test.safetensors".into());
            manifest.save(out)?;
            train.save_safetensors(format!("{out}/train.safetensors"))?;
            test.save_safetensors(format!("{out}/test.safetensors"))?;
            println!(
                "Generated ATDS v1 dataset ({}, {} train / {} test) -> {}/",
                modality.as_str(),
                train.num_samples,
                test.num_samples,
                out
            );
        }
        "train" => {
            let spec_path = flag(&args, "--spec").unwrap_or("spec.json");
            let data_dir = flag(&args, "--data").unwrap_or("atds_data");
            let out = flag(&args, "--out").unwrap_or("model.safetensors");
            let epochs: usize = flag(&args, "--epochs").unwrap_or("6").parse().unwrap_or(6);
            let batch_size: usize = flag(&args, "--batch").unwrap_or("8").parse().unwrap_or(8);
            let lr: f64 = flag(&args, "--lr")
                .unwrap_or("0.005")
                .parse()
                .unwrap_or(5e-3);

            let spec = ModelSpec::load(spec_path)?;
            let (_manifest, train_split) =
                DatasetSplit::load_from_dir(data_dir, "train", &Device::Cpu)?;
            let varmap = VarMap::new();
            let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
            let model = AutoTransformer::from_spec(spec.clone(), vb)?;
            let cfg = TrainConfig {
                epochs,
                batch_size,
                lr,
                ..Default::default()
            };
            let report = train_model(&model, &varmap, &train_split, &cfg, &dev)?;
            save_checkpoint(out, &spec, &varmap)?;
            println!(
                "Trained '{}' on {:?} ({} trainable params). Loss: {:.4} -> {:.4}. Saved {}",
                spec.name,
                dev,
                report.trainable_params,
                report.epoch_losses.first().copied().unwrap_or(0.0),
                report.epoch_losses.last().copied().unwrap_or(0.0),
                out
            );
        }
        "finetune" => {
            let ckpt = flag(&args, "--checkpoint").unwrap_or("model.safetensors");
            let data_dir = flag(&args, "--data").unwrap_or("atds_data");
            let out = flag(&args, "--out").unwrap_or("model_ft.safetensors");
            let epochs: usize = flag(&args, "--epochs").unwrap_or("4").parse().unwrap_or(4);
            let freeze_blocks: usize = flag(&args, "--freeze-blocks")
                .unwrap_or("1")
                .parse()
                .unwrap_or(1);
            let lr: f64 = flag(&args, "--lr")
                .unwrap_or("0.001")
                .parse()
                .unwrap_or(1e-3);

            let (model, varmap) = load_checkpoint(ckpt, DType::F32, &dev)?;
            let (_manifest, train_split) =
                DatasetSplit::load_from_dir(data_dir, "train", &Device::Cpu)?;
            let mut freeze_prefixes = vec!["stem.".to_string()];
            for i in 0..freeze_blocks {
                freeze_prefixes.push(format!("blocks.{i}."));
            }
            let cfg = TrainConfig {
                epochs,
                batch_size: 8,
                lr,
                freeze_prefixes,
                ..Default::default()
            };
            let report = train_model(&model, &varmap, &train_split, &cfg, &dev)?;
            save_checkpoint(out, &model.spec, &varmap)?;
            println!(
                "Fine-tuned '{}' ({} trainable, {} frozen params). Loss: {:.4} -> {:.4}. Saved {}",
                model.spec.name,
                report.trainable_params,
                report.frozen_params,
                report.epoch_losses.first().copied().unwrap_or(0.0),
                report.epoch_losses.last().copied().unwrap_or(0.0),
                out
            );
        }
        "eval" => {
            let ckpt = flag(&args, "--checkpoint").unwrap_or("model.safetensors");
            let data_dir = flag(&args, "--data").unwrap_or("atds_data");
            let split_name = flag(&args, "--split").unwrap_or("test");
            let (model, _vm) = load_checkpoint(ckpt, DType::F32, &dev)?;
            let (_manifest, split) =
                DatasetSplit::load_from_dir(data_dir, split_name, &Device::Cpu)?;
            let m = evaluate_model(&model, &split, 8, &dev)?;
            println!(
                "Eval '{}' on '{}' ({} samples): loss = {:.4}, accuracy = {}",
                model.spec.name,
                split_name,
                m.samples,
                m.loss,
                m.accuracy
                    .map(|a| format!("{:.1}%", a * 100.0))
                    .unwrap_or_else(|| "n/a".into())
            );
        }
        "infer" => {
            let ckpt = flag(&args, "--checkpoint").unwrap_or("model.safetensors");
            let (model, _vm) = load_checkpoint(ckpt, DType::F32, &dev)?;
            if model.spec.task == TaskKind::CausalLm {
                let prompt: Vec<u32> = flag(&args, "--prompt")
                    .unwrap_or("1,2,3,4")
                    .split(',')
                    .filter_map(|s| s.trim().parse().ok())
                    .collect();
                let steps: usize = flag(&args, "--steps").unwrap_or("8").parse().unwrap_or(8);
                let out = model.generate_greedy(&prompt, steps, &dev)?;
                println!("Generated token IDs: {:?}", out);
            } else {
                let data_dir = flag(&args, "--data").unwrap_or("atds_data");
                let (_manifest, split) =
                    DatasetSplit::load_from_dir(data_dir, "test", &Device::Cpu)?;
                let batch = split.gather_batch(&[0, 1, 2, 3], &dev)?;
                let preds = model.predict_classes(&batch)?;
                println!("Predicted classes (first 4 test samples): {:?}", preds);
            }
        }
        _ => {
            println!("attention-rs AutoTransformer CLI");
            println!("Commands: init | synth-data | train | finetune | eval | infer");
            println!(
                "Presets:  llama3, deepseek-mla, amazon-ergo, qwen3-next, diff-transformer, vit, audio-ast, video-timesformer, mmdit"
            );
        }
    }
    Ok(())
}
