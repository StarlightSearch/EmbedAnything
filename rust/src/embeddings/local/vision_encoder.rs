#[cfg(feature = "mkl")]
extern crate intel_mkl_src;

#[cfg(feature = "accelerate")]
extern crate accelerate_src;

use std::{collections::HashMap, fs, path::Path};

use anyhow::{anyhow, bail, Context, Error as E, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::{Module, VarBuilder};
use serde_json::Value;

use crate::{
    embeddings::{
        embed::{ClassifyImage, EmbedData, EmbedImage, EmbeddingResult},
        select_device,
    },
    hf_hub_utils::{build_client, download_file, model_repo, ModelRepo},
    models::{
        clip::div_l2_norm,
        dinov2::DinoVisionTransformer,
        resnet::{ResNetBackbone, ResNetConfig},
    },
};

/// The local Candle vision architectures supported by this encoder path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionArchitecture {
    DinoV2,
    ResNet18,
}

/// How images should be resized before the model-specific crop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VisionResizeMode {
    /// Preserve the legacy DINOv2 behavior: resize directly to a square.
    Exact(usize),
    /// Resize the shortest edge, then center-crop.
    ShortestEdgeThenCenterCrop { resize: usize, crop: usize },
}

/// Resampling filter used during image resize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionResampleFilter {
    Nearest,
    Lanczos3,
    Triangle,
    CatmullRom,
}

impl VisionResampleFilter {
    fn imageops(self) -> image::imageops::FilterType {
        match self {
            Self::Nearest => image::imageops::FilterType::Nearest,
            Self::Lanczos3 => image::imageops::FilterType::Lanczos3,
            Self::Triangle => image::imageops::FilterType::Triangle,
            Self::CatmullRom => image::imageops::FilterType::CatmullRom,
        }
    }
}

/// Model-specific preprocessing configuration.
#[derive(Debug, Clone)]
pub struct VisionPreprocessConfig {
    pub resize_mode: VisionResizeMode,
    pub filter: VisionResampleFilter,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl VisionPreprocessConfig {
    pub fn crop_size(&self) -> usize {
        match self.resize_mode {
            VisionResizeMode::Exact(size) => size,
            VisionResizeMode::ShortestEdgeThenCenterCrop { crop, .. } => crop,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ResizeGeometry {
    resize_width: u32,
    resize_height: u32,
    crop_size: u32,
    crop_x: u32,
    crop_y: u32,
}

pub enum VisionEncoderModel {
    Dino(DinoVisionTransformer),
    ResNet(ResNetBackbone),
}

impl VisionEncoderModel {
    /// Legacy public feature-extraction entry point retained for compatibility.
    ///
    /// New code can use [`VisionEncoderModel::forward_features`], which returns
    /// `anyhow::Result` and includes model-specific context.
    pub fn get_image_features(&self, image: &Tensor) -> Result<Tensor, candle_core::Error> {
        match self {
            VisionEncoderModel::Dino(model) => model.forward(image),
            VisionEncoderModel::ResNet(model) => model
                .forward_features(image)
                .map_err(|error| candle_core::Error::Msg(format!("{error:#}"))),
        }
    }

    pub fn forward_features(&self, image: &Tensor) -> Result<Tensor> {
        match self {
            VisionEncoderModel::Dino(model) => model
                .forward(image)
                .context("DINOv2 feature forward pass failed"),
            VisionEncoderModel::ResNet(model) => model.forward_features(image),
        }
    }

    pub fn forward_logits(&self, image: &Tensor) -> Result<Option<Tensor>> {
        match self {
            VisionEncoderModel::Dino(_) => Ok(None),
            VisionEncoderModel::ResNet(model) => model.forward_logits(image),
        }
    }
}

pub struct VisionEncoderEmbedder {
    /// Hugging Face model identifier used for loading and error messages.
    pub model_id: String,
    pub model: VisionEncoderModel,
    pub device: Device,
    /// Retained for compatibility with the original DINOv2 wrapper.
    pub crop_size: usize,
    pub preprocess: VisionPreprocessConfig,
    pub feature_dim: usize,
    pub num_classes: Option<usize>,
}

impl Default for VisionEncoderEmbedder {
    fn default() -> Self {
        Self::new("facebook/dinov2-small", None, None).unwrap()
    }
}

/// Minimal DINOv2 config fields required by the local model wrapper.
struct DinoConfig {
    depth: usize,
    embed_dim: usize,
    num_heads: usize,
    image_size: usize,
    patch_size: usize,
}

impl DinoConfig {
    fn from_hf_config(config: &Value) -> Result<Self> {
        let field = |name: &str| -> Result<usize> {
            config
                .get(name)
                .and_then(Value::as_u64)
                .map(|value| value as usize)
                .ok_or_else(|| anyhow!("DINOv2 config is missing integer field `{name}`"))
        };
        Ok(Self {
            depth: field("num_hidden_layers")?,
            embed_dim: field("hidden_size")?,
            num_heads: field("num_attention_heads")?,
            image_size: field("image_size")?,
            patch_size: field("patch_size")?,
        })
    }
}

impl VisionEncoderEmbedder {
    /// Legacy DINOv2 constructor. It now delegates to the architecture-aware
    /// factory so both DINOv2 and ResNet-18 use the same integration path.
    pub fn new(model_id: &str, revision: Option<&str>, token: Option<&str>) -> Result<Self, E> {
        Self::from_pretrained_hf(model_id, revision, token)
    }

    /// Load a supported local Candle vision model from Hugging Face.
    ///
    /// Config and preprocessor files are read before weights so unsupported or
    /// malformed models fail without downloading a checkpoint.
    pub fn from_pretrained_hf(
        model_id: &str,
        revision: Option<&str>,
        token: Option<&str>,
    ) -> Result<Self, E> {
        Self::from_pretrained_hf_inner(model_id, revision, token)
            .with_context(|| format!("failed to load vision model `{model_id}`"))
    }

    fn from_pretrained_hf_inner(
        model_id: &str,
        revision: Option<&str>,
        token: Option<&str>,
    ) -> Result<Self, E> {
        let client = build_client(token)?;
        let repo = model_repo(&client, model_id);
        let device = select_device();

        let config_json = read_repo_json(&repo, "config.json", revision)?;
        let preprocess_json = read_repo_json(&repo, "preprocessor_config.json", revision)?;
        let architecture = detect_vision_architecture(&config_json)?;
        let preprocess = parse_vision_preprocess(&preprocess_json, architecture)?;

        let (model, feature_dim, num_classes) = match architecture {
            VisionArchitecture::DinoV2 => {
                let config = DinoConfig::from_hf_config(&config_json)?;
                let vb = load_dino_var_builder(&repo, revision, &device)?;
                let model = DinoVisionTransformer::new(
                    vb,
                    config.depth,
                    config.embed_dim,
                    config.num_heads,
                    config.image_size,
                    config.patch_size,
                )
                .context("failed to construct the DINOv2 model")?;
                (VisionEncoderModel::Dino(model), config.embed_dim, None)
            }
            VisionArchitecture::ResNet18 => {
                let config = ResNetConfig::from_hf_config(&config_json)?;
                let model = ResNetBackbone::from_pretrained(&repo, revision, &device, &config)?;
                let feature_dim = model.feature_dim();
                let num_classes = model.num_classes();
                (VisionEncoderModel::ResNet(model), feature_dim, num_classes)
            }
        };

        Ok(Self {
            model_id: model_id.to_string(),
            model,
            device,
            crop_size: preprocess.crop_size(),
            preprocess,
            feature_dim,
            num_classes,
        })
    }

    fn load_image<T: AsRef<Path>>(&self, path: T) -> Result<Tensor> {
        let path = path.as_ref();
        let image = image::ImageReader::open(path)
            .with_context(|| format!("failed to open image {:?}", path))?
            .decode()
            .with_context(|| format!("failed to decode image {:?}", path))?;

        let (width, height) = (image.width(), image.height());
        let geometry = resize_geometry(width, height, &self.preprocess.resize_mode)?;
        let resized = image.resize_exact(
            geometry.resize_width,
            geometry.resize_height,
            self.preprocess.filter.imageops(),
        );
        let rgb = resized.to_rgb8();
        let cropped = match self.preprocess.resize_mode {
            VisionResizeMode::Exact(_) => rgb,
            VisionResizeMode::ShortestEdgeThenCenterCrop { .. } => image::imageops::crop_imm(
                &rgb,
                geometry.crop_x,
                geometry.crop_y,
                geometry.crop_size,
                geometry.crop_size,
            )
            .to_image(),
        };

        let (height, width) = (cropped.height(), cropped.width());
        let raw = cropped.into_raw();
        let image = Tensor::from_vec(raw, (height as usize, width as usize, 3), &self.device)?
            .permute((2, 0, 1))?
            .to_dtype(DType::F32)?
            .affine(0.00392156862745098, 0.)?;

        let mean = Tensor::new(self.preprocess.mean.as_slice(), &self.device)?
            .unsqueeze(1)?
            .unsqueeze(2)?;
        let std = Tensor::new(self.preprocess.std.as_slice(), &self.device)?
            .unsqueeze(1)?
            .unsqueeze(2)?;
        Ok(image.broadcast_sub(&mean)?.broadcast_div(&std)?)
    }

    fn load_images<T: AsRef<Path>>(&self, paths: &[T]) -> Result<Tensor> {
        let mut images = Vec::with_capacity(paths.len());
        for path in paths {
            images.push(self.load_image(path)?);
        }
        Tensor::stack(&images, 0).context("failed to stack the image batch")
    }

    /// Return raw, unnormalized classification logits for one image.
    ///
    /// The trunk runs once and its pooled features are passed through the
    /// classifier head loaded from the same checkpoint. No softmax, top-k
    /// filtering, label mapping, or L2 normalization is applied.
    pub fn classify_image<T: AsRef<Path>>(&self, image_path: T) -> Result<Vec<f32>> {
        self.ensure_classification_supported()?;
        let image = self.load_image(image_path)?.unsqueeze(0)?;
        let logits = self
            .model
            .forward_logits(&image)?
            .ok_or_else(|| self.classification_not_supported())?;
        let mut rows = logits.to_vec2::<f32>()?;
        rows.pop()
            .ok_or_else(|| anyhow!("classification produced an empty batch"))
    }

    /// Return raw, unnormalized classification logits for a batch of images.
    ///
    /// Images are processed in chunks of `batch_size` (default 32). The trunk
    /// runs once per chunk, and each image's pooled features are passed through
    /// the classifier head.
    pub fn classify_images<T: AsRef<Path>>(
        &self,
        image_paths: &[T],
        batch_size: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        self.ensure_classification_supported()?;
        let batch_size = validated_batch_size(batch_size)?;
        let mut output = Vec::with_capacity(image_paths.len());
        for image_batch in image_paths.chunks(batch_size) {
            let images = self.load_images(image_batch)?;
            let logits = self
                .model
                .forward_logits(&images)?
                .ok_or_else(|| self.classification_not_supported())?;
            output.extend(logits.to_vec2::<f32>()?);
        }
        Ok(output)
    }

    pub fn supports_classification(&self) -> bool {
        self.num_classes.is_some()
    }

    fn ensure_classification_supported(&self) -> Result<()> {
        if self.supports_classification() {
            Ok(())
        } else {
            Err(self.classification_not_supported())
        }
    }

    fn classification_not_supported(&self) -> anyhow::Error {
        anyhow!(
            "model `{}` does not expose classification logits; it may be a feature-only checkpoint",
            self.model_id
        )
    }
}

impl ClassifyImage for VisionEncoderEmbedder {
    fn classify_image<T: AsRef<Path>>(&self, image_path: T) -> Result<Vec<f32>> {
        VisionEncoderEmbedder::classify_image(self, image_path)
    }

    fn classify_images<T: AsRef<Path>>(
        &self,
        image_paths: &[T],
        batch_size: Option<usize>,
    ) -> Result<Vec<Vec<f32>>> {
        VisionEncoderEmbedder::classify_images(self, image_paths, batch_size)
    }

    fn supports_classification(&self) -> bool {
        VisionEncoderEmbedder::supports_classification(self)
    }
}

impl EmbedImage for VisionEncoderEmbedder {
    async fn embed_image_batch<T: AsRef<Path>>(
        &self,
        image_paths: &[T],
        batch_size: Option<usize>,
    ) -> anyhow::Result<Vec<EmbedData>> {
        let batch_size = validated_batch_size(batch_size)?;
        let mut encodings = Vec::new();
        for image_batch in image_paths.chunks(batch_size) {
            let images = self.load_images(image_batch)?;
            let batch_encodings = self.model.forward_features(&images)?;
            let normalized_encodings = div_l2_norm(&batch_encodings)?.to_vec2::<f32>()?;
            encodings.extend(normalized_encodings);
        }

        let embeddings = encodings
            .iter()
            .zip(image_paths)
            .map(|(data, path)| -> Result<EmbedData> {
                let path = path.as_ref();
                let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
                let file_name = canonical
                    .to_str()
                    .ok_or_else(|| anyhow!("image path is not valid UTF-8: {:?}", canonical))?
                    .to_string();
                let mut metadata = HashMap::new();
                metadata.insert("file_name".to_string(), file_name);
                Ok(EmbedData::new(
                    EmbeddingResult::DenseVector(data.to_vec()),
                    path.to_str().map(|value| value.to_string()),
                    Some(metadata),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(embeddings)
    }

    async fn embed_image<T: AsRef<Path>>(
        &self,
        image_path: T,
        metadata: Option<HashMap<String, String>>,
    ) -> anyhow::Result<EmbedData> {
        let image = self.load_image(&image_path)?.unsqueeze(0)?;
        let encoding = self.model.forward_features(&image)?;
        let normalized_encoding = div_l2_norm(&encoding)?.to_vec2::<f32>()?;
        let values = normalized_encoding
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("feature forward pass produced an empty batch"))?;
        Ok(EmbedData::new(
            EmbeddingResult::DenseVector(values),
            None,
            metadata,
        ))
    }

    async fn embed_pdf<T: AsRef<Path>>(
        &self,
        _pdf_path: T,
        _batch_size: Option<usize>,
    ) -> anyhow::Result<Vec<EmbedData>> {
        Err(anyhow!(
            "PDF embedding is not supported for vision model `{}`",
            self.model_id
        ))
    }
}

fn validated_batch_size(batch_size: Option<usize>) -> Result<usize> {
    let batch_size = batch_size.unwrap_or(32);
    if batch_size == 0 {
        bail!("batch_size must be greater than zero");
    }
    Ok(batch_size)
}

fn resize_geometry(
    width: u32,
    height: u32,
    resize_mode: &VisionResizeMode,
) -> Result<ResizeGeometry> {
    if width == 0 || height == 0 {
        bail!("image has zero width or height");
    }
    match *resize_mode {
        VisionResizeMode::Exact(size) => {
            if size == 0 {
                bail!("exact resize size must be greater than zero");
            }
            let size = u32::try_from(size)
                .with_context(|| format!("exact resize size {size} exceeds u32"))?;
            Ok(ResizeGeometry {
                resize_width: size,
                resize_height: size,
                crop_size: size,
                crop_x: 0,
                crop_y: 0,
            })
        }
        VisionResizeMode::ShortestEdgeThenCenterCrop { resize, crop } => {
            if resize == 0 || crop == 0 {
                bail!("resize and crop sizes must be greater than zero");
            }
            if resize < crop {
                bail!("resize size {resize} is smaller than crop size {crop}");
            }

            // Match Hugging Face's get_resize_output_image_size: the shorter
            // edge is exactly `resize`; the longer edge is
            // floor(resize * longer / shorter). Integer arithmetic avoids
            // floating-point off-by-one errors (for example 49x49 -> 255
            // instead of 256).
            let (resized_width, resized_height) = if width <= height {
                (resize, scale_longer_edge(resize, height, width)?)
            } else {
                (scale_longer_edge(resize, width, height)?, resize)
            };
            if resized_width < crop || resized_height < crop {
                bail!(
                    "resized image {resized_width}x{resized_height} is smaller than crop size {crop}"
                );
            }

            let resized_width = u32::try_from(resized_width)
                .with_context(|| format!("resized width {resized_width} exceeds u32"))?;
            let resized_height = u32::try_from(resized_height)
                .with_context(|| format!("resized height {resized_height} exceeds u32"))?;
            let crop =
                u32::try_from(crop).with_context(|| format!("crop size {crop} exceeds u32"))?;
            Ok(ResizeGeometry {
                resize_width: resized_width,
                resize_height: resized_height,
                crop_size: crop,
                crop_x: (resized_width - crop) / 2,
                crop_y: (resized_height - crop) / 2,
            })
        }
    }
}

fn scale_longer_edge(resize: usize, longer: u32, shorter: u32) -> Result<usize> {
    let numerator = (resize as u64)
        .checked_mul(longer as u64)
        .ok_or_else(|| anyhow!("resized dimension calculation overflowed"))?;
    let value = numerator / shorter as u64;
    usize::try_from(value).map_err(|_| anyhow!("resized dimension {value} exceeds usize"))
}

fn read_repo_json(repo: &ModelRepo, filename: &str, revision: Option<&str>) -> Result<Value> {
    let path = download_file(repo, filename, revision)
        .with_context(|| format!("failed to download `{filename}` from the model repository"))?;
    let text = fs::read_to_string(&path)
        .with_context(|| format!("failed to read downloaded `{filename}` at {:?}", path))?;
    serde_json::from_str(&text).with_context(|| format!("failed to parse `{filename}` as JSON"))
}

fn load_dino_var_builder(
    repo: &ModelRepo,
    revision: Option<&str>,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    match download_file(repo, "model.safetensors", revision) {
        Ok(path) => unsafe {
            VarBuilder::from_mmaped_safetensors(&[path], DType::F32, device)
                .context("failed to load DINOv2 safetensors")
        },
        Err(safetensors_error) => {
            let path = download_file(repo, "pytorch_model.bin", revision).with_context(|| {
                format!(
                    "DINOv2 safetensors unavailable ({safetensors_error}); \
                     no usable `pytorch_model.bin` fallback"
                )
            })?;
            VarBuilder::from_pth(path, DType::F32, device)
                .context("failed to load DINOv2 pytorch_model.bin")
        }
    }
}

fn detect_vision_architecture(config: &Value) -> Result<VisionArchitecture> {
    let architecture = config
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|architectures| architectures.first())
        .and_then(Value::as_str);
    let model_type = config.get("model_type").and_then(Value::as_str);

    match architecture {
        Some("Dinov2Model") => Ok(VisionArchitecture::DinoV2),
        Some("ResNetForImageClassification") | Some("ResNetModel") => {
            Ok(VisionArchitecture::ResNet18)
        }
        _ => match model_type {
            Some("dinov2") => Ok(VisionArchitecture::DinoV2),
            Some("resnet") => Ok(VisionArchitecture::ResNet18),
            _ => bail!(
                "unsupported vision architecture: architectures={architecture:?}, model_type={model_type:?}. \
                 Supported local Candle vision architectures: DINOv2 and ResNet-18"
            ),
        },
    }
}

fn parse_vision_preprocess(
    config: &Value,
    architecture: VisionArchitecture,
) -> Result<VisionPreprocessConfig> {
    let mean = parse_color_triplet(config, "image_mean")?.unwrap_or([0.485, 0.456, 0.406]);
    let std = parse_color_triplet(config, "image_std")?.unwrap_or([0.229, 0.224, 0.225]);
    if mean.iter().any(|value| !value.is_finite())
        || std.iter().any(|value| !value.is_finite() || *value <= 0.0)
    {
        bail!(
            "preprocessor `image_mean` and `image_std` must be finite, and `image_std` must be greater than zero"
        );
    }
    let filter = parse_resample_filter(config, architecture)?;

    let resize_mode = match architecture {
        VisionArchitecture::DinoV2 => {
            // DINOv2 keeps the legacy behavior: resize directly to the
            // configured square crop size and use a Catmull-Rom filter.
            let crop = parse_crop_size(config, "crop_size")?;
            VisionResizeMode::Exact(crop)
        }
        VisionArchitecture::ResNet18 => {
            validate_resnet_processor_flags(config)?;

            let crop_pct_value =
                match config.get("crop_pct") {
                    None | Some(Value::Null) => None,
                    Some(value) => Some(value.as_f64().ok_or_else(|| {
                        anyhow!("ResNet preprocessor `crop_pct` must be a number")
                    })?),
                };
            if let Some(crop_pct) = crop_pct_value {
                if !(crop_pct > 0.0 && crop_pct <= 1.0) {
                    bail!("ResNet preprocessor `crop_pct` must be in (0, 1], got {crop_pct}");
                }
            }
            let crop_pct = crop_pct_value.unwrap_or(224.0 / 256.0);

            let size_value = config.get("size");
            let size = if size_value.is_some() {
                Some(parse_size_field(config)?)
            } else {
                None
            };
            let shortest_edge = size_value
                .and_then(Value::as_object)
                .and_then(|value| value.get("shortest_edge"))
                .and_then(Value::as_u64)
                .map(|value| value as usize);
            let crop_size = if config.get("crop_size").is_some() {
                Some(parse_crop_size(config, "crop_size")?)
            } else {
                None
            };
            if let Some(shortest_edge) = shortest_edge {
                // An explicit `size.shortest_edge` is the resize target, not a
                // crop size. `crop_size` is authoritative when present;
                // otherwise an explicit `crop_pct` derives the crop, and a
                // missing `crop_pct` means no center crop.
                if shortest_edge == 0 {
                    bail!("ResNet preprocessor `size.shortest_edge` must be greater than zero");
                }
                let crop = match crop_size {
                    Some(crop) => {
                        if shortest_edge < crop {
                            bail!(
                                "ResNet preprocessor `size.shortest_edge` {shortest_edge} is smaller than crop size {crop}"
                            );
                        }
                        if let Some(crop_pct_value) = crop_pct_value {
                            let implied = resize_from_crop(crop, crop_pct_value)?;
                            if implied != shortest_edge {
                                bail!(
                                    "ResNet preprocessor `crop_pct` implies resize size {implied}, but `size.shortest_edge` is {shortest_edge}"
                                );
                            }
                        }
                        crop
                    }
                    None => match crop_pct_value {
                        Some(crop_pct_value) => {
                            let crop = ((shortest_edge as f64) * crop_pct_value).floor() as usize;
                            if crop == 0 {
                                bail!(
                                    "ResNet preprocessor `crop_pct` produced a zero crop size from shortest edge {shortest_edge}"
                                );
                            }
                            crop
                        }
                        None => shortest_edge,
                    },
                };
                VisionResizeMode::ShortestEdgeThenCenterCrop {
                    resize: shortest_edge,
                    crop,
                }
            } else {
                let crop = crop_size.or(size).ok_or_else(|| {
                    anyhow!("ResNet preprocessor must define `size` or `crop_size`")
                })?;
                if let (Some(size), Some(crop_size)) = (size, crop_size) {
                    if size != crop_size {
                        bail!(
                            "ResNet preprocessor has inconsistent `size` {size} and `crop_size` {crop_size}"
                        );
                    }
                }
                if crop >= 384 {
                    // This mirrors the ConvNeXt image processor used by the
                    // Hugging Face ResNet checkpoints: large crops are warped
                    // directly to a square instead of shortest-edge resize + crop.
                    VisionResizeMode::Exact(crop)
                } else {
                    VisionResizeMode::ShortestEdgeThenCenterCrop {
                        resize: resize_from_crop(crop, crop_pct)?,
                        crop,
                    }
                }
            }
        }
    };

    Ok(VisionPreprocessConfig {
        resize_mode,
        filter,
        mean,
        std,
    })
}

fn parse_resample_filter(
    config: &Value,
    architecture: VisionArchitecture,
) -> Result<VisionResampleFilter> {
    if architecture == VisionArchitecture::DinoV2 {
        return Ok(VisionResampleFilter::CatmullRom);
    }
    match config.get("resample") {
        None | Some(Value::Null) => Ok(VisionResampleFilter::CatmullRom),
        Some(value) => match value.as_u64() {
            Some(0) => Ok(VisionResampleFilter::Nearest),
            Some(1) => Ok(VisionResampleFilter::Lanczos3),
            Some(2) => Ok(VisionResampleFilter::Triangle),
            Some(3) => Ok(VisionResampleFilter::CatmullRom),
            Some(other) => bail!(
                "unsupported ResNet preprocessor `resample` value {other}; expected 0 (nearest), 1 (lanczos3), 2 (bilinear), or 3 (bicubic)"
            ),
            None => bail!("ResNet preprocessor `resample` must be an integer"),
        },
    }
}

fn validate_resnet_processor_flags(config: &Value) -> Result<()> {
    for key in [
        "do_resize",
        "do_rescale",
        "do_normalize",
        "do_center_crop",
        "do_convert_rgb",
    ] {
        require_true_processor_flag(config, key)?;
    }
    if let Some(value) = config.get("rescale_factor") {
        let factor = value
            .as_f64()
            .ok_or_else(|| anyhow!("ResNet preprocessor `rescale_factor` must be a number"))?;
        let expected = 1.0 / 255.0;
        if (factor - expected).abs() > 1e-12 {
            bail!(
                "unsupported ResNet preprocessor `rescale_factor` {factor}; only 1/255 is supported"
            );
        }
    }
    Ok(())
}

fn require_true_processor_flag(config: &Value, key: &str) -> Result<()> {
    match config.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(value) => match value.as_bool() {
            Some(true) => Ok(()),
            Some(false) => bail!(
                "unsupported ResNet preprocessor `{key}=false`; the ResNet pipeline requires {key}=true"
            ),
            None => bail!("ResNet preprocessor `{key}` must be a boolean"),
        },
    }
}

fn resize_from_crop(crop: usize, crop_pct: f64) -> Result<usize> {
    let resize = ((crop as f64) / crop_pct).floor() as usize;
    if resize < crop {
        bail!("ResNet preprocessor produced resize size {resize} smaller than crop size {crop}");
    }
    Ok(resize)
}

fn parse_color_triplet(config: &Value, key: &str) -> Result<Option<[f32; 3]>> {
    let value = match config.get(key) {
        None | Some(Value::Null) => return Ok(None),
        Some(value) => value,
    };
    let values = value
        .as_array()
        .ok_or_else(|| anyhow!("preprocessor `{key}` must be an array of three numbers"))?;
    if values.len() != 3 {
        bail!("preprocessor `{key}` must contain exactly three numbers");
    }
    let mut result = [0.0f32; 3];
    for (index, value) in values.iter().enumerate() {
        result[index] = value
            .as_f64()
            .ok_or_else(|| anyhow!("preprocessor `{key}` contains a non-number"))?
            as f32;
    }
    Ok(Some(result))
}

fn parse_crop_size(config: &Value, key: &str) -> Result<usize> {
    let value = config
        .get(key)
        .ok_or_else(|| anyhow!("preprocessor is missing `{key}`"))?;
    let size = if let Some(size) = value.as_u64() {
        size as usize
    } else if let Some(height) = value.get("height").and_then(Value::as_u64) {
        height as usize
    } else {
        bail!("preprocessor `{key}` must be a number or an object with `height`");
    };
    if size == 0 {
        bail!("preprocessor `{key}` must be greater than zero");
    }
    Ok(size)
}

fn parse_size_field(config: &Value) -> Result<usize> {
    let value = config
        .get("size")
        .ok_or_else(|| anyhow!("preprocessor is missing `size`"))?;
    let size = if let Some(size) = value.as_u64() {
        size as usize
    } else if let Some(height) = value.get("height").and_then(Value::as_u64) {
        height as usize
    } else if let Some(shortest_edge) = value.get("shortest_edge").and_then(Value::as_u64) {
        shortest_edge as usize
    } else {
        bail!("preprocessor `size` must be a number or an object with `height` or `shortest_edge`");
    };
    if size == 0 {
        bail!("preprocessor `size` must be greater than zero");
    }
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_resnet_preprocessor() {
        let value = serde_json::json!({
            "crop_pct": 0.875,
            "size": 224,
            "resample": 3,
            "image_mean": [0.485, 0.456, 0.406],
            "image_std": [0.229, 0.224, 0.225]
        });
        let config = parse_vision_preprocess(&value, VisionArchitecture::ResNet18).unwrap();
        assert_eq!(
            config.resize_mode,
            VisionResizeMode::ShortestEdgeThenCenterCrop {
                resize: 256,
                crop: 224
            }
        );
        assert_eq!(config.filter, VisionResampleFilter::CatmullRom);
        assert_eq!(config.mean, [0.485, 0.456, 0.406]);
        assert_eq!(config.std, [0.229, 0.224, 0.225]);
    }

    #[test]
    fn parses_resnet_crop_size_and_shortest_edge_forms() {
        let value = serde_json::json!({
            "crop_pct": 0.875,
            "crop_size": {"height": 224, "width": 224},
            "resample": 3
        });
        let config = parse_vision_preprocess(&value, VisionArchitecture::ResNet18).unwrap();
        assert_eq!(config.crop_size(), 224);

        let value = serde_json::json!({
            "crop_pct": 0.875,
            "size": {"shortest_edge": 256},
            "resample": 3
        });
        let config = parse_vision_preprocess(&value, VisionArchitecture::ResNet18).unwrap();
        assert_eq!(
            config.resize_mode,
            VisionResizeMode::ShortestEdgeThenCenterCrop {
                resize: 256,
                crop: 224
            }
        );

        let value = serde_json::json!({
            "size": {"shortest_edge": 256},
            "resample": 3
        });
        let config = parse_vision_preprocess(&value, VisionArchitecture::ResNet18).unwrap();
        assert_eq!(
            config.resize_mode,
            VisionResizeMode::ShortestEdgeThenCenterCrop {
                resize: 256,
                crop: 256
            }
        );
    }

    #[test]
    fn parses_resnet_explicit_shortest_edge_and_crop_size() {
        let value = serde_json::json!({
            "size": {"shortest_edge": 256},
            "crop_size": {"height": 224, "width": 224},
            "resample": 3
        });
        let config = parse_vision_preprocess(&value, VisionArchitecture::ResNet18).unwrap();
        assert_eq!(
            config.resize_mode,
            VisionResizeMode::ShortestEdgeThenCenterCrop {
                resize: 256,
                crop: 224
            }
        );
    }

    #[test]
    fn rejects_inconsistent_resnet_size_and_crop_size() {
        let value = serde_json::json!({
            "size": 224,
            "crop_size": {"height": 256, "width": 256}
        });
        let error = parse_vision_preprocess(&value, VisionArchitecture::ResNet18)
            .unwrap_err()
            .to_string();
        assert!(error.contains("inconsistent"));
    }

    #[test]
    fn rejects_conflicting_resnet_explicit_resize_and_crop_pct() {
        let value = serde_json::json!({
            "size": {"shortest_edge": 256},
            "crop_size": {"height": 224, "width": 224},
            "crop_pct": 0.5
        });
        let error = parse_vision_preprocess(&value, VisionArchitecture::ResNet18)
            .unwrap_err()
            .to_string();
        assert!(error.contains("crop_pct"));
        assert!(error.contains("shortest_edge"));
    }

    #[test]
    fn validates_resnet_processor_flags() {
        let valid = serde_json::json!({
            "size": 224,
            "do_resize": true,
            "do_rescale": true,
            "do_normalize": true,
            "do_center_crop": true,
            "do_convert_rgb": true,
            "rescale_factor": 0.00392156862745098
        });
        assert!(parse_vision_preprocess(&valid, VisionArchitecture::ResNet18).is_ok());

        for (key, value) in [
            ("do_resize", serde_json::json!(false)),
            ("do_rescale", serde_json::json!(false)),
            ("do_normalize", serde_json::json!(false)),
            ("do_center_crop", serde_json::json!(false)),
            ("do_convert_rgb", serde_json::json!(false)),
            ("do_resize", serde_json::json!("yes")),
            ("rescale_factor", serde_json::json!(0.5)),
        ] {
            let mut config = serde_json::json!({"size": 224});
            config[key] = value;
            assert!(
                parse_vision_preprocess(&config, VisionArchitecture::ResNet18).is_err(),
                "expected `{key}` to be rejected"
            );
        }
    }

    #[test]
    fn uses_hf_default_crop_pct_when_absent() {
        let value = serde_json::json!({"size": 224, "resample": 3});
        let config = parse_vision_preprocess(&value, VisionArchitecture::ResNet18).unwrap();
        assert_eq!(
            config.resize_mode,
            VisionResizeMode::ShortestEdgeThenCenterCrop {
                resize: 256,
                crop: 224
            }
        );
    }

    #[test]
    fn large_resnet_crop_uses_direct_resize() {
        let value = serde_json::json!({"size": 384, "crop_pct": 1.0, "resample": 3});
        let config = parse_vision_preprocess(&value, VisionArchitecture::ResNet18).unwrap();
        assert_eq!(config.resize_mode, VisionResizeMode::Exact(384));
    }

    #[test]
    fn preserves_dino_exact_resize_and_filter() {
        let value = serde_json::json!({
            "crop_size": {"height": 224, "width": 224},
            "resample": 3,
            "image_mean": [0.485, 0.456, 0.406],
            "image_std": [0.229, 0.224, 0.225]
        });
        let config = parse_vision_preprocess(&value, VisionArchitecture::DinoV2).unwrap();
        assert_eq!(config.resize_mode, VisionResizeMode::Exact(224));
        assert_eq!(config.filter, VisionResampleFilter::CatmullRom);
    }

    #[test]
    fn parses_resnet_resample_filters() {
        for (value, expected) in [
            (0, VisionResampleFilter::Nearest),
            (1, VisionResampleFilter::Lanczos3),
            (2, VisionResampleFilter::Triangle),
            (3, VisionResampleFilter::CatmullRom),
        ] {
            let config = serde_json::json!({"size": 224, "resample": value});
            let parsed = parse_vision_preprocess(&config, VisionArchitecture::ResNet18).unwrap();
            assert_eq!(parsed.filter, expected);
        }

        let config = serde_json::json!({"size": 224, "resample": 99});
        assert!(parse_vision_preprocess(&config, VisionArchitecture::ResNet18).is_err());
    }

    #[test]
    fn computes_resize_geometry_like_hf() {
        let mode = VisionResizeMode::ShortestEdgeThenCenterCrop {
            resize: 256,
            crop: 224,
        };
        assert_eq!(
            resize_geometry(640, 480, &mode).unwrap(),
            ResizeGeometry {
                resize_width: 341,
                resize_height: 256,
                crop_size: 224,
                crop_x: 58,
                crop_y: 16
            }
        );
        assert_eq!(
            resize_geometry(480, 640, &mode).unwrap(),
            ResizeGeometry {
                resize_width: 256,
                resize_height: 341,
                crop_size: 224,
                crop_x: 16,
                crop_y: 58
            }
        );
        assert_eq!(
            resize_geometry(256, 256, &mode).unwrap(),
            ResizeGeometry {
                resize_width: 256,
                resize_height: 256,
                crop_size: 224,
                crop_x: 16,
                crop_y: 16
            }
        );
        assert_eq!(
            resize_geometry(100, 1000, &mode).unwrap(),
            ResizeGeometry {
                resize_width: 256,
                resize_height: 2560,
                crop_size: 224,
                crop_x: 16,
                crop_y: 1168
            }
        );
        assert_eq!(
            resize_geometry(49, 49, &mode).unwrap(),
            ResizeGeometry {
                resize_width: 256,
                resize_height: 256,
                crop_size: 224,
                crop_x: 16,
                crop_y: 16
            }
        );
        assert_eq!(
            resize_geometry(103, 200, &mode).unwrap(),
            ResizeGeometry {
                resize_width: 256,
                resize_height: 497,
                crop_size: 224,
                crop_x: 16,
                crop_y: 136
            }
        );
        assert_eq!(
            resize_geometry(200, 103, &mode).unwrap(),
            ResizeGeometry {
                resize_width: 497,
                resize_height: 256,
                crop_size: 224,
                crop_x: 136,
                crop_y: 16
            }
        );
        assert_eq!(
            resize_geometry(100, 80, &mode).unwrap(),
            ResizeGeometry {
                resize_width: 320,
                resize_height: 256,
                crop_size: 224,
                crop_x: 48,
                crop_y: 16
            }
        );
    }

    #[test]
    fn computes_exact_geometry() {
        assert_eq!(
            resize_geometry(640, 480, &VisionResizeMode::Exact(224)).unwrap(),
            ResizeGeometry {
                resize_width: 224,
                resize_height: 224,
                crop_size: 224,
                crop_x: 0,
                crop_y: 0
            }
        );
    }

    #[test]
    fn rejects_zero_dimensions_and_invalid_preprocess() {
        assert!(resize_geometry(
            0,
            10,
            &VisionResizeMode::ShortestEdgeThenCenterCrop {
                resize: 256,
                crop: 224
            }
        )
        .is_err());

        for value in [
            serde_json::json!({"size": 0}),
            serde_json::json!({"size": 224, "crop_pct": 0.0}),
            serde_json::json!({"size": 224, "crop_pct": 1.5}),
            serde_json::json!({"size": 224, "image_mean": [0.1, 0.2]}),
            serde_json::json!({"size": 224, "image_std": "not-an-array"}),
            serde_json::json!({"size": 224, "image_std": [0.229, 0.0, 0.225]}),
            serde_json::json!({"size": 224, "resample": "bicubic"}),
        ] {
            assert!(
                parse_vision_preprocess(&value, VisionArchitecture::ResNet18).is_err(),
                "expected invalid preprocessor config to be rejected: {value}"
            );
        }
    }

    #[test]
    fn validates_batch_size() {
        assert_eq!(validated_batch_size(None).unwrap(), 32);
        assert_eq!(validated_batch_size(Some(4)).unwrap(), 4);
        assert!(validated_batch_size(Some(0)).is_err());
    }

    #[test]
    fn detects_resnet_architecture() {
        let value = serde_json::json!({
            "architectures": ["ResNetForImageClassification"],
            "model_type": "resnet"
        });
        assert_eq!(
            detect_vision_architecture(&value).unwrap(),
            VisionArchitecture::ResNet18
        );

        let value = serde_json::json!({"model_type": "resnet"});
        assert_eq!(
            detect_vision_architecture(&value).unwrap(),
            VisionArchitecture::ResNet18
        );

        let value = serde_json::json!({"architectures": ["ResNetModel"]});
        assert_eq!(
            detect_vision_architecture(&value).unwrap(),
            VisionArchitecture::ResNet18
        );
    }

    #[test]
    fn detects_dino_architecture() {
        let value = serde_json::json!({"architectures": ["Dinov2Model"], "model_type": "dinov2"});
        assert_eq!(
            detect_vision_architecture(&value).unwrap(),
            VisionArchitecture::DinoV2
        );
        let value = serde_json::json!({"model_type": "dinov2"});
        assert_eq!(
            detect_vision_architecture(&value).unwrap(),
            VisionArchitecture::DinoV2
        );
    }

    #[test]
    fn rejects_unknown_architecture() {
        let value = serde_json::json!({
            "architectures": ["SomeFutureVisionModel"],
            "model_type": "unknown"
        });
        let error = detect_vision_architecture(&value).unwrap_err().to_string();
        assert!(error.contains("unsupported vision architecture"));
    }
}
