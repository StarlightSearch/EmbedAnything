//! ResNet-18 integration for EmbedAnything.
//!
//! The Hugging Face Transformers ResNet checkpoints use a different tensor
//! layout than Candle's ResNet implementation. This module concentrates all
//! checkpoint-specific knowledge (name mapping, validation, classifier head)
//! so the rest of the vision pipeline can treat it as a regular backbone.

use std::collections::{HashMap, HashSet};

use anyhow::{anyhow, bail, Context, Result};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};
use candle_nn::{linear, Func, Linear, Module, VarBuilder};
use candle_transformers::models::resnet;
use serde_json::Value;

use crate::hf_hub_utils::{download_file, ModelRepo};

/// Parsed configuration for the ResNet-18 backbone.
///
/// This deliberately accepts only the basic ResNet-18 layout for now. Other
/// ResNet variants can be added by extending this parser and the backbone
/// constructor without touching the embedding/classification APIs.
#[derive(Debug, Clone)]
pub struct ResNetConfig {
    pub feature_dim: usize,
    pub num_classes: Option<usize>,
    /// `ResNetForImageClassification` checkpoints must include a classifier.
    pub requires_classifier: bool,
    pub layer_type: String,
    pub depths: Vec<usize>,
    pub num_channels: usize,
}

impl ResNetConfig {
    pub fn from_hf_config(config: &Value) -> Result<Self> {
        let architecture = config
            .get("architectures")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .unwrap_or("");
        let model_type = config
            .get("model_type")
            .and_then(Value::as_str)
            .unwrap_or("");

        if !matches!(architecture, "ResNetForImageClassification" | "ResNetModel")
            && model_type != "resnet"
        {
            bail!(
                "unsupported ResNet architecture: architectures={:?}, model_type={:?}",
                architecture,
                model_type
            );
        }
        let requires_classifier = architecture == "ResNetForImageClassification";

        let layer_type = config
            .get("layer_type")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("ResNet config is missing `layer_type`"))?
            .to_string();
        if layer_type != "basic" {
            bail!("unsupported ResNet variant: layer_type={layer_type}; only basic ResNet-18 is supported");
        }

        let depths = parse_usize_array(config, "depths")?;
        if depths != [2, 2, 2, 2] {
            bail!(
                "unsupported ResNet variant: depths={:?}; only ResNet-18 depths [2,2,2,2] is supported",
                depths
            );
        }

        let hidden_sizes = parse_usize_array(config, "hidden_sizes")?;
        if hidden_sizes != [64, 128, 256, 512] {
            bail!(
                "unsupported ResNet variant: hidden_sizes={:?}; only ResNet-18 hidden sizes [64,128,256,512] are supported",
                hidden_sizes
            );
        }
        let feature_dim = hidden_sizes[3];

        let embedding_size = optional_usize(config, "embedding_size", 64)?;
        if embedding_size != 64 {
            bail!("unsupported ResNet embedding size: {embedding_size}; ResNet-18 expects 64");
        }

        let hidden_act = config
            .get("hidden_act")
            .and_then(Value::as_str)
            .unwrap_or("relu");
        if hidden_act != "relu" {
            bail!("unsupported ResNet activation: {hidden_act}; only ReLU is supported");
        }

        let downsample_in_first_stage = config
            .get("downsample_in_first_stage")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        if downsample_in_first_stage {
            bail!("unsupported ResNet variant: `downsample_in_first_stage` must be false for ResNet-18");
        }

        let num_channels = optional_usize(config, "num_channels", 3)?;
        if num_channels != 3 {
            bail!("unsupported ResNet input channels: {num_channels}; expected 3");
        }

        let num_labels = match config.get("num_labels") {
            None | Some(Value::Null) => None,
            Some(value) => Some(value.as_u64().ok_or_else(|| {
                anyhow!("ResNet config `num_labels` must be a non-negative integer")
            })? as usize),
        }
        .filter(|classes| *classes > 0);
        let id2label_len = match config.get("id2label") {
            None | Some(Value::Null) => None,
            Some(Value::Object(labels)) => Some(labels.len()).filter(|classes| *classes > 0),
            Some(_) => bail!("ResNet config `id2label` must be an object"),
        };
        let num_classes = match (num_labels, id2label_len) {
            (Some(labels), Some(id2label)) if labels != id2label => bail!(
                "ResNet config declares num_labels={labels} but id2label has {id2label} entries"
            ),
            (Some(labels), _) => Some(labels),
            (None, Some(id2label)) => Some(id2label),
            (None, None) => None,
        };

        Ok(Self {
            feature_dim,
            num_classes,
            requires_classifier,
            layer_type,
            depths,
            num_channels,
        })
    }
}

fn optional_usize(config: &Value, key: &str, default: usize) -> Result<usize> {
    match config.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_u64()
            .map(|value| value as usize)
            .ok_or_else(|| anyhow!("ResNet config `{key}` must be a non-negative integer")),
    }
}

fn parse_usize_array(config: &Value, key: &str) -> Result<Vec<usize>> {
    let values = config
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("ResNet config is missing `{key}`"))?;
    values
        .iter()
        .map(|v| {
            v.as_u64()
                .map(|n| n as usize)
                .ok_or_else(|| anyhow!("ResNet config `{key}` contains a non-integer value"))
        })
        .collect()
}

/// ResNet-18 trunk plus the optional ImageNet classification head.
///
/// The trunk is `resnet18_no_final_layer`, so feature extraction never applies
/// the classifier. The classifier is loaded separately from the same
/// safetensors checkpoint and is applied to the pooled features only when
/// classification is requested.
pub struct ResNetBackbone {
    trunk: Func<'static>,
    classifier: Option<Linear>,
    feature_dim: usize,
    num_classes: Option<usize>,
}

impl ResNetBackbone {
    pub(crate) fn from_pretrained(
        repo: &ModelRepo,
        revision: Option<&str>,
        device: &Device,
        config: &ResNetConfig,
    ) -> Result<Self> {
        let path = download_file(repo, "model.safetensors", revision).with_context(|| {
            "failed to download `model.safetensors`; ResNet-18 only supports safetensors checkpoints"
        })?;
        let safetensors = unsafe {
            MmapedSafetensors::new(&path)
                .with_context(|| format!("failed to mmap ResNet checkpoint {:?}", path))?
        };
        Self::from_safetensors(safetensors, device, config)
    }

    fn from_safetensors(
        safetensors: MmapedSafetensors,
        device: &Device,
        config: &ResNetConfig,
    ) -> Result<Self> {
        let (feature_dim, num_classes) = validate_checkpoint(&safetensors, config)?;

        let vb = VarBuilder::from_backend(Box::new(safetensors), DType::F32, device.clone())
            .rename_f(candle_to_hf_name);
        let trunk = resnet::resnet18_no_final_layer(vb.clone())
            .context("failed to construct the ResNet-18 trunk from the checkpoint")?;

        let classifier = match num_classes {
            Some(classes) => Some(
                linear(feature_dim, classes, vb.pp("fc"))
                    .context("failed to construct the ResNet-18 classification head")?,
            ),
            None => None,
        };

        Ok(Self {
            trunk,
            classifier,
            feature_dim,
            num_classes,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_test_safetensors(
        path: &std::path::Path,
        device: &Device,
        config: &ResNetConfig,
    ) -> Result<Self> {
        let safetensors = unsafe {
            MmapedSafetensors::new(path)
                .with_context(|| format!("failed to mmap test ResNet checkpoint {:?}", path))?
        };
        Self::from_safetensors(safetensors, device, config)
    }

    pub fn forward_features(&self, pixel_values: &Tensor) -> Result<Tensor> {
        self.trunk
            .forward(pixel_values)
            .context("ResNet-18 feature forward pass failed")
    }

    pub fn forward_logits(&self, pixel_values: &Tensor) -> Result<Option<Tensor>> {
        let features = self.forward_features(pixel_values)?;
        match &self.classifier {
            Some(classifier) => classifier
                .forward(&features)
                .map(Some)
                .context("ResNet-18 classification forward pass failed"),
            None => Ok(None),
        }
    }

    pub fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    pub fn num_classes(&self) -> Option<usize> {
        self.num_classes
    }
}

/// Validate the ResNet checkpoint before Candle starts requesting tensors.
///
/// This catches missing, unexpected, and shape-mismatched parameters with
/// model-level context. The only ignored tensors are the exact PyTorch
/// batch-tracking counters that correspond to known batch-normalization
/// layers; they are optional buffers and are never consumed by Candle.
fn validate_checkpoint(
    safetensors: &MmapedSafetensors,
    config: &ResNetConfig,
) -> Result<(usize, Option<usize>)> {
    let actual: HashMap<String, Vec<usize>> = safetensors
        .tensors()
        .into_iter()
        .map(|(name, view)| (name, view.shape().to_vec()))
        .collect();
    validate_tensor_map(&actual, config)
}

fn validate_tensor_map(
    actual: &HashMap<String, Vec<usize>>,
    config: &ResNetConfig,
) -> Result<(usize, Option<usize>)> {
    let expected = expected_trunk_hf_tensors(config);
    for (name, shape) in &expected {
        let actual_shape = actual
            .get(name)
            .ok_or_else(|| anyhow!("ResNet checkpoint is missing required tensor `{name}`"))?;
        if actual_shape != shape {
            bail!(
                "ResNet tensor `{name}` has shape {:?}, expected {:?}",
                actual_shape,
                shape
            );
        }
    }

    let classifier_weight = actual.get("classifier.1.weight").cloned();
    let classifier_bias = actual.get("classifier.1.bias").cloned();

    let num_classes = match (classifier_weight, classifier_bias) {
        (Some(weight), Some(bias)) => {
            if weight.len() != 2 {
                bail!(
                    "ResNet classifier weight `classifier.1.weight` must be 2-D, got {:?}",
                    weight
                );
            }
            if weight[0] == 0 {
                bail!("ResNet classifier weight has zero output classes");
            }
            if weight[1] != config.feature_dim {
                bail!(
                    "ResNet classifier input dimension is {}, expected {}",
                    weight[1],
                    config.feature_dim
                );
            }
            if bias != vec![weight[0]] {
                bail!(
                    "ResNet classifier bias shape {:?} does not match weight output dimension {}",
                    bias,
                    weight[0]
                );
            }
            if let Some(expected_classes) = config.num_classes {
                if expected_classes != weight[0] {
                    bail!(
                        "ResNet config declares {expected_classes} classes, classifier weight has {}",
                        weight[0]
                    );
                }
            }
            Some(weight[0])
        }
        (None, None) => {
            if config.requires_classifier {
                bail!("ResNet classification checkpoint has no classifier head");
            }
            None
        }
        _ => bail!("ResNet checkpoint has an incomplete classifier head"),
    };

    let allowed_counters: HashSet<String> = expected_batch_tracking_counters(&expected)
        .into_iter()
        .collect();
    let mut unexpected = Vec::new();
    for (name, shape) in actual {
        if expected
            .iter()
            .any(|(expected_name, _)| expected_name == name)
            || name == "classifier.1.weight"
            || name == "classifier.1.bias"
        {
            continue;
        }
        if allowed_counters.contains(name) {
            if !shape.is_empty() {
                bail!(
                    "ResNet batch-tracking counter `{name}` must be a scalar, got shape {:?}",
                    shape
                );
            }
            continue;
        }
        unexpected.push(name);
    }
    if !unexpected.is_empty() {
        unexpected.sort();
        bail!(
            "ResNet checkpoint contains unexpected tensor(s): {}",
            unexpected
                .iter()
                .map(|s| s.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }

    Ok((config.feature_dim, num_classes))
}

fn expected_trunk_hf_tensors(config: &ResNetConfig) -> Vec<(String, Vec<usize>)> {
    expected_trunk_candle_tensors(config)
        .into_iter()
        .map(|(name, shape)| (candle_to_hf_name(&name), shape))
        .collect()
}

fn expected_batch_tracking_counters(expected: &[(String, Vec<usize>)]) -> Vec<String> {
    expected
        .iter()
        .filter_map(|(name, _)| {
            name.strip_suffix(".normalization.running_var")
                .map(|prefix| format!("{prefix}.normalization.num_batches_tracked"))
        })
        .collect()
}

fn expected_trunk_candle_tensors(config: &ResNetConfig) -> Vec<(String, Vec<usize>)> {
    let mut tensors = Vec::new();
    tensors.push(("conv1.weight".to_string(), vec![64, 3, 7, 7]));
    for field in ["weight", "bias", "running_mean", "running_var"] {
        tensors.push((format!("bn1.{field}"), vec![64]));
    }

    let channels = [64usize, 64, 128, 256, 512];
    for stage in 1..=4 {
        let c_in = channels[stage - 1];
        let c_out = channels[stage];
        for block in 0..2 {
            let in_channels = if block == 0 { c_in } else { c_out };
            let prefix = format!("layer{stage}.{block}");
            tensors.push((
                format!("{prefix}.conv1.weight"),
                vec![c_out, in_channels, 3, 3],
            ));
            tensors.push((format!("{prefix}.conv2.weight"), vec![c_out, c_out, 3, 3]));
            for field in ["weight", "bias", "running_mean", "running_var"] {
                tensors.push((format!("{prefix}.bn1.{field}"), vec![c_out]));
                tensors.push((format!("{prefix}.bn2.{field}"), vec![c_out]));
            }
            if stage > 1 && block == 0 {
                tensors.push((
                    format!("{prefix}.downsample.0.weight"),
                    vec![c_out, c_in, 1, 1],
                ));
                for field in ["weight", "bias", "running_mean", "running_var"] {
                    tensors.push((format!("{prefix}.downsample.1.{field}"), vec![c_out]));
                }
            }
        }
    }

    // The trunk function itself must still match the parsed config.
    debug_assert_eq!(config.feature_dim, channels[4]);
    debug_assert_eq!(config.layer_type, "basic");
    debug_assert_eq!(config.depths, [2, 2, 2, 2]);
    tensors
}

/// Translate a Candle/torchvision tensor name into the corresponding
/// Hugging Face Transformers ResNet tensor name.
fn candle_to_hf_name(name: &str) -> String {
    if name == "conv1.weight" {
        return "resnet.embedder.embedder.convolution.weight".to_string();
    }
    if let Some(field) = name.strip_prefix("bn1.") {
        return format!("resnet.embedder.embedder.normalization.{field}");
    }
    if name == "fc.weight" {
        return "classifier.1.weight".to_string();
    }
    if name == "fc.bias" {
        return "classifier.1.bias".to_string();
    }

    let Some(rest) = name.strip_prefix("layer") else {
        return name.to_string();
    };
    let parts: Vec<&str> = rest.split('.').collect();
    if parts.len() < 4 {
        return name.to_string();
    }
    let Ok(stage) = parts[0].parse::<usize>() else {
        return name.to_string();
    };
    let Ok(block) = parts[1].parse::<usize>() else {
        return name.to_string();
    };
    if stage == 0 || stage > 4 || block > 1 {
        return name.to_string();
    }

    match parts[2] {
        "conv1" | "conv2" => {
            let layer = if parts[2] == "conv1" { 0 } else { 1 };
            if parts[3] == "weight" {
                return format!(
                    "resnet.encoder.stages.{}.layers.{block}.layer.{layer}.convolution.weight",
                    stage - 1
                );
            }
        }
        "bn1" | "bn2" => {
            let layer = if parts[2] == "bn1" { 0 } else { 1 };
            if parts.len() >= 4 {
                return format!(
                    "resnet.encoder.stages.{}.layers.{block}.layer.{layer}.normalization.{}",
                    stage - 1,
                    parts[3]
                );
            }
        }
        "downsample" if parts.len() >= 5 => {
            if parts[3] == "0" && parts[4] == "weight" {
                return format!(
                    "resnet.encoder.stages.{}.layers.{block}.shortcut.convolution.weight",
                    stage - 1
                );
            }
            if parts[3] == "1" {
                return format!(
                    "resnet.encoder.stages.{}.layers.{block}.shortcut.normalization.{}",
                    stage - 1,
                    parts[4]
                );
            }
        }
        _ => {}
    }

    name.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;

    use crate::embeddings::embed::EmbedImage;
    use crate::embeddings::local::vision_encoder::{
        VisionEncoderEmbedder, VisionEncoderModel, VisionPreprocessConfig, VisionResampleFilter,
        VisionResizeMode,
    };
    use tempdir::TempDir;

    fn valid_config() -> Value {
        serde_json::json!({
            "architectures": ["ResNetForImageClassification"],
            "model_type": "resnet",
            "layer_type": "basic",
            "depths": [2, 2, 2, 2],
            "hidden_sizes": [64, 128, 256, 512],
            "embedding_size": 64,
            "hidden_act": "relu",
            "downsample_in_first_stage": false,
            "num_channels": 3,
            "id2label": {"0": "a", "1": "b"}
        })
    }

    fn valid_tensor_map() -> HashMap<String, Vec<usize>> {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map: HashMap<String, Vec<usize>> =
            expected_trunk_hf_tensors(&config).into_iter().collect();
        map.insert("classifier.1.weight".to_string(), vec![2, 512]);
        map.insert("classifier.1.bias".to_string(), vec![2]);
        map
    }

    fn feature_only_config() -> Value {
        let mut value = valid_config();
        value["architectures"] = serde_json::json!(["ResNetModel"]);
        value.as_object_mut().unwrap().remove("id2label");
        value
    }

    fn tensor_map(config: &ResNetConfig, with_classifier: bool) -> HashMap<String, Tensor> {
        let mut map: HashMap<String, Tensor> = expected_trunk_hf_tensors(config)
            .into_iter()
            .map(|(name, shape)| {
                (
                    name,
                    Tensor::full(0.01f32, shape.as_slice(), &Device::Cpu).unwrap(),
                )
            })
            .collect();
        if with_classifier {
            map.insert(
                "classifier.1.weight".to_string(),
                Tensor::full(0.01f32, (2, 512), &Device::Cpu).unwrap(),
            );
            map.insert(
                "classifier.1.bias".to_string(),
                Tensor::full(0.01f32, (2,), &Device::Cpu).unwrap(),
            );
        }
        map
    }

    fn save_tensor_map(map: &HashMap<String, Tensor>) -> (TempDir, std::path::PathBuf) {
        let directory = TempDir::new("embedanything-resnet18-test").unwrap();
        let path = directory.path().join("model.safetensors");
        candle_core::safetensors::save(map, &path).unwrap();
        (directory, path)
    }

    fn validate_saved(path: &Path, config: &ResNetConfig) -> Result<(usize, Option<usize>)> {
        let safetensors = unsafe {
            MmapedSafetensors::new(path)
                .with_context(|| format!("failed to mmap test checkpoint {:?}", path))?
        };
        validate_checkpoint(&safetensors, config)
    }

    fn expected_validation_error(path: &Path, config: &ResNetConfig) -> String {
        match validate_saved(path, config) {
            Ok(_) => panic!("expected checkpoint validation to fail for {:?}", path),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn parses_valid_resnet18_config() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        assert_eq!(config.feature_dim, 512);
        assert_eq!(config.num_classes, Some(2));
        assert!(config.requires_classifier);
        assert_eq!(config.depths, [2, 2, 2, 2]);
    }

    #[test]
    fn parses_resnet_model_architecture_without_classifier() {
        let mut value = valid_config();
        value["architectures"] = serde_json::json!(["ResNetModel"]);
        value.as_object_mut().unwrap().remove("id2label");
        let config = ResNetConfig::from_hf_config(&value).unwrap();
        assert_eq!(config.num_classes, None);
        assert!(!config.requires_classifier);
    }

    #[test]
    fn falls_back_to_num_labels() {
        let mut value = valid_config();
        value.as_object_mut().unwrap().remove("id2label");
        value["num_labels"] = serde_json::json!(1000);
        let config = ResNetConfig::from_hf_config(&value).unwrap();
        assert_eq!(config.num_classes, Some(1000));
    }

    #[test]
    fn rejects_inconsistent_num_labels() {
        let mut value = valid_config();
        value["num_labels"] = serde_json::json!(1000);
        let err = ResNetConfig::from_hf_config(&value)
            .unwrap_err()
            .to_string();
        assert!(err.contains("num_labels=1000"));
    }

    #[test]
    fn rejects_bottleneck_variant() {
        let mut value = valid_config();
        value["layer_type"] = serde_json::json!("bottleneck");
        let err = ResNetConfig::from_hf_config(&value)
            .unwrap_err()
            .to_string();
        assert!(err.contains("only basic ResNet-18"));
    }

    #[test]
    fn rejects_unsupported_variants_and_fields() {
        for (key, value) in [
            ("depths", serde_json::json!([3, 4, 6, 3])),
            ("hidden_sizes", serde_json::json!([64, 128, 256, 1024])),
            ("embedding_size", serde_json::json!(128)),
            ("hidden_act", serde_json::json!("gelu")),
            ("downsample_in_first_stage", serde_json::json!(true)),
            ("num_channels", serde_json::json!(1)),
        ] {
            let mut config = valid_config();
            config[key] = value;
            assert!(
                ResNetConfig::from_hf_config(&config).is_err(),
                "expected `{key}` to be rejected"
            );
        }
    }

    #[test]
    fn rejects_missing_and_invalid_fields() {
        for key in ["layer_type", "depths", "hidden_sizes"] {
            let mut config = valid_config();
            config.as_object_mut().unwrap().remove(key);
            assert!(
                ResNetConfig::from_hf_config(&config).is_err(),
                "expected missing `{key}` to be rejected"
            );
        }

        let mut config = valid_config();
        config["num_labels"] = serde_json::json!("many");
        assert!(ResNetConfig::from_hf_config(&config).is_err());

        let mut config = valid_config();
        config["id2label"] = serde_json::json!(["a", "b"]);
        assert!(ResNetConfig::from_hf_config(&config).is_err());
    }

    #[test]
    fn rejects_unknown_architecture() {
        let mut value = valid_config();
        value["architectures"] = serde_json::json!(["SomeFutureVisionModel"]);
        value["model_type"] = serde_json::json!("unknown");
        let err = ResNetConfig::from_hf_config(&value)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsupported ResNet architecture"));
    }

    #[test]
    fn maps_hf_trunk_and_classifier_names() {
        assert_eq!(
            candle_to_hf_name("conv1.weight"),
            "resnet.embedder.embedder.convolution.weight"
        );
        assert_eq!(
            candle_to_hf_name("bn1.running_var"),
            "resnet.embedder.embedder.normalization.running_var"
        );
        assert_eq!(
            candle_to_hf_name("layer1.0.conv1.weight"),
            "resnet.encoder.stages.0.layers.0.layer.0.convolution.weight"
        );
        assert_eq!(
            candle_to_hf_name("layer2.0.downsample.0.weight"),
            "resnet.encoder.stages.1.layers.0.shortcut.convolution.weight"
        );
        assert_eq!(
            candle_to_hf_name("layer3.1.downsample.1.bias"),
            "resnet.encoder.stages.2.layers.1.shortcut.normalization.bias"
        );
        assert_eq!(
            candle_to_hf_name("layer4.1.bn2.running_mean"),
            "resnet.encoder.stages.3.layers.1.layer.1.normalization.running_mean"
        );
        assert_eq!(candle_to_hf_name("fc.weight"), "classifier.1.weight");
        assert_eq!(candle_to_hf_name("fc.bias"), "classifier.1.bias");
    }

    #[test]
    fn expected_trunk_has_100_tensors_and_20_counters() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let expected = expected_trunk_hf_tensors(&config);
        assert_eq!(expected.len(), 100);
        assert_eq!(expected_batch_tracking_counters(&expected).len(), 20);
    }

    #[test]
    fn validates_complete_checkpoint_map() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let (feature_dim, num_classes) = validate_tensor_map(&valid_tensor_map(), &config).unwrap();
        assert_eq!(feature_dim, 512);
        assert_eq!(num_classes, Some(2));
    }

    #[test]
    fn ignores_known_batch_tracking_counters() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = valid_tensor_map();
        let counter = expected_batch_tracking_counters(&expected_trunk_hf_tensors(&config))
            .into_iter()
            .next()
            .unwrap();
        map.insert(counter, vec![]);
        assert!(validate_tensor_map(&map, &config).is_ok());
    }

    #[test]
    fn rejects_malformed_batch_tracking_counter() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = valid_tensor_map();
        let counter = expected_batch_tracking_counters(&expected_trunk_hf_tensors(&config))
            .into_iter()
            .next()
            .unwrap();
        map.insert(counter, vec![1]);
        let err = validate_tensor_map(&map, &config).unwrap_err().to_string();
        assert!(err.contains("must be a scalar"));
    }

    #[test]
    fn rejects_missing_tensor() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = valid_tensor_map();
        map.remove("resnet.encoder.stages.2.layers.1.layer.0.normalization.weight");
        let err = validate_tensor_map(&map, &config).unwrap_err().to_string();
        assert!(err.contains("stages.2.layers.1.layer.0.normalization.weight"));
    }

    #[test]
    fn rejects_shape_mismatch() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = valid_tensor_map();
        map.insert(
            "resnet.encoder.stages.1.layers.0.shortcut.convolution.weight".to_string(),
            vec![128, 64, 3, 3],
        );
        let err = validate_tensor_map(&map, &config).unwrap_err().to_string();
        assert!(err.contains("shape"));
    }

    #[test]
    fn rejects_unexpected_tensor() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = valid_tensor_map();
        map.insert("resnet.extra.weight".to_string(), vec![1]);
        let err = validate_tensor_map(&map, &config).unwrap_err().to_string();
        assert!(err.contains("unexpected"));
        assert!(err.contains("resnet.extra.weight"));
    }

    #[test]
    fn rejects_missing_or_incomplete_classifier() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();

        let mut map = valid_tensor_map();
        map.remove("classifier.1.weight");
        map.remove("classifier.1.bias");
        let err = validate_tensor_map(&map, &config).unwrap_err().to_string();
        assert!(err.contains("no classifier head"));

        let mut map = valid_tensor_map();
        map.remove("classifier.1.bias");
        let err = validate_tensor_map(&map, &config).unwrap_err().to_string();
        assert!(err.contains("incomplete classifier"));
    }

    #[test]
    fn validates_classifier_shapes_independently() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();

        let mut map = valid_tensor_map();
        map.insert("classifier.1.weight".to_string(), vec![2, 256]);
        assert!(validate_tensor_map(&map, &config)
            .unwrap_err()
            .to_string()
            .contains("input dimension"));

        let mut map = valid_tensor_map();
        map.insert("classifier.1.bias".to_string(), vec![3]);
        assert!(validate_tensor_map(&map, &config)
            .unwrap_err()
            .to_string()
            .contains("bias shape"));

        let mut map = valid_tensor_map();
        map.insert("classifier.1.weight".to_string(), vec![3, 512]);
        map.insert("classifier.1.bias".to_string(), vec![3]);
        assert!(validate_tensor_map(&map, &config)
            .unwrap_err()
            .to_string()
            .contains("declares 2 classes"));

        let mut map = valid_tensor_map();
        map.insert("classifier.1.weight".to_string(), vec![512]);
        assert!(validate_tensor_map(&map, &config)
            .unwrap_err()
            .to_string()
            .contains("must be 2-D"));

        let mut map = valid_tensor_map();
        map.insert("classifier.1.weight".to_string(), vec![0, 512]);
        map.insert("classifier.1.bias".to_string(), vec![0]);
        assert!(validate_tensor_map(&map, &config)
            .unwrap_err()
            .to_string()
            .contains("zero output classes"));
    }

    #[test]
    fn accepts_checkpoint_classifier_without_config_classes() {
        let mut value = valid_config();
        value.as_object_mut().unwrap().remove("id2label");
        let config = ResNetConfig::from_hf_config(&value).unwrap();
        let (_feature_dim, num_classes) =
            validate_tensor_map(&valid_tensor_map(), &config).unwrap();
        assert_eq!(num_classes, Some(2));
    }

    #[test]
    fn accepts_feature_only_checkpoint_for_resnet_model() {
        let mut value = valid_config();
        value["architectures"] = serde_json::json!(["ResNetModel"]);
        let config = ResNetConfig::from_hf_config(&value).unwrap();
        assert!(!config.requires_classifier);
        let mut map = valid_tensor_map();
        map.remove("classifier.1.weight");
        map.remove("classifier.1.bias");
        let (_feature_dim, num_classes) = validate_tensor_map(&map, &config).unwrap();
        assert_eq!(num_classes, None);
    }

    #[test]
    fn feature_only_checkpoint_embeds_512d_and_rejects_classification() {
        let config = ResNetConfig::from_hf_config(&feature_only_config()).unwrap();
        let map = tensor_map(&config, false);
        let (_directory, path) = save_tensor_map(&map);
        let backbone = ResNetBackbone::from_test_safetensors(&path, &Device::Cpu, &config).unwrap();
        assert_eq!(backbone.feature_dim(), 512);
        assert_eq!(backbone.num_classes(), None);

        let embedder = VisionEncoderEmbedder {
            model_id: "test/resnet18-feature-only".to_string(),
            model: VisionEncoderModel::ResNet(backbone),
            device: Device::Cpu,
            crop_size: 224,
            preprocess: VisionPreprocessConfig {
                resize_mode: VisionResizeMode::ShortestEdgeThenCenterCrop {
                    resize: 256,
                    crop: 224,
                },
                filter: VisionResampleFilter::CatmullRom,
                mean: [0.485, 0.456, 0.406],
                std: [0.229, 0.224, 0.225],
            },
            feature_dim: 512,
            num_classes: None,
        };
        let image = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../test_files/clip/monkey1.jpg");
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let data = runtime
            .block_on(embedder.embed_image(&image, None))
            .expect("feature-only embedding failed");
        let values = data
            .embedding
            .to_dense()
            .expect("feature-only output was not dense");
        assert_eq!(values.len(), 512);
        assert!(values.iter().all(|value| value.is_finite()));
        let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "feature norm was {norm}");

        let error = embedder
            .classify_image("definitely-not-an-image.jpg")
            .expect_err("feature-only model must reject classification");
        let message = error.to_string();
        assert!(message.contains("does not expose classification logits"));
        assert!(!message.contains("failed to open image"));
    }

    #[test]
    fn rejects_missing_trunk_tensor_in_safetensors() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = tensor_map(&config, true);
        map.remove("resnet.embedder.embedder.convolution.weight");
        let (_directory, path) = save_tensor_map(&map);
        let error = expected_validation_error(&path, &config);
        assert!(error.contains("missing required tensor"));
        assert!(error.contains("convolution.weight"));
    }

    #[test]
    fn rejects_missing_classifier_weight_in_safetensors() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = tensor_map(&config, true);
        map.remove("classifier.1.weight");
        let (_directory, path) = save_tensor_map(&map);
        let error = expected_validation_error(&path, &config);
        assert!(error.contains("incomplete classifier"));
    }

    #[test]
    fn rejects_missing_classifier_bias_in_safetensors() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = tensor_map(&config, true);
        map.remove("classifier.1.bias");
        let (_directory, path) = save_tensor_map(&map);
        let error = expected_validation_error(&path, &config);
        assert!(error.contains("incomplete classifier"));
    }

    #[test]
    fn rejects_tensor_shape_mismatch_in_safetensors() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = tensor_map(&config, true);
        map.insert(
            "resnet.encoder.stages.1.layers.0.shortcut.convolution.weight".to_string(),
            Tensor::full(0.01f32, (1,), &Device::Cpu).unwrap(),
        );
        let (_directory, path) = save_tensor_map(&map);
        let error = expected_validation_error(&path, &config);
        assert!(error.contains("shape"));
    }

    #[test]
    fn rejects_unexpected_tensor_in_safetensors() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = tensor_map(&config, true);
        map.insert(
            "resnet.unexpected.weight".to_string(),
            Tensor::full(0.01f32, (1,), &Device::Cpu).unwrap(),
        );
        let (_directory, path) = save_tensor_map(&map);
        let error = expected_validation_error(&path, &config);
        assert!(error.contains("unexpected"));
        assert!(error.contains("resnet.unexpected.weight"));
    }

    #[test]
    fn accepts_known_batch_tracking_counters_in_safetensors() {
        let config = ResNetConfig::from_hf_config(&valid_config()).unwrap();
        let mut map = tensor_map(&config, true);
        for name in expected_batch_tracking_counters(&expected_trunk_hf_tensors(&config)) {
            map.insert(
                name,
                Tensor::new(0i64, &Device::Cpu).expect("failed to create counter tensor"),
            );
        }
        let (_directory, path) = save_tensor_map(&map);
        let (feature_dim, num_classes) = validate_saved(&path, &config).unwrap();
        assert_eq!(feature_dim, 512);
        assert_eq!(num_classes, Some(2));
    }

    #[test]
    fn accepts_feature_only_checkpoint_in_safetensors() {
        let config = ResNetConfig::from_hf_config(&feature_only_config()).unwrap();
        let map = tensor_map(&config, false);
        let (_directory, path) = save_tensor_map(&map);
        let (feature_dim, num_classes) = validate_saved(&path, &config).unwrap();
        assert_eq!(feature_dim, 512);
        assert_eq!(num_classes, None);
    }
}
