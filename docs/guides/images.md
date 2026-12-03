# Searching Images

EmbedAnything enables semantic image search using vision-language models like CLIP and SigLip. These models can understand both images and text, allowing you to search images using natural language queries.

## Overview

Image search with EmbedAnything works by:
1. **Embedding images**: Converting images into high-dimensional vectors
2. **Embedding queries**: Converting text queries into the same vector space
3. **Similarity search**: Finding images with similar embeddings to your query

## Basic Image Search

```python
import embed_anything
import numpy as np
from embed_anything import EmbeddingModel, WhichModel

# Load CLIP model for image-text embeddings
model = EmbeddingModel.from_pretrained_hf(
    model_id="openai/clip-vit-base-patch16"
)

# Embed all images in a directory
data = embed_anything.embed_image_directory("test_files", embedder=model)

# Convert embeddings to numpy array
embeddings = np.array([item.embedding for item in data])

# Embed a text query
query = ["Photo of a monkey"]
query_embedding = np.array(
    embed_anything.embed_query(query, embedder=model)[0].embedding
)

# Calculate cosine similarities
similarities = np.dot(embeddings, query_embedding)

# Find most similar images
most_similar_idx = np.argmax(similarities)
print(f"Most similar image: {data[most_similar_idx].text}")
print(f"Similarity score: {similarities[most_similar_idx]:.4f}")
```

## Ranking Multiple Results

```python
import embed_anything
import numpy as np
from embed_anything import EmbeddingModel, WhichModel

# Load model
model = EmbeddingModel.from_pretrained_hf(
    model_id="openai/clip-vit-base-patch16"
)

# Embed images
data = embed_anything.embed_image_directory("test_files", embedder=model)
embeddings = np.array([item.embedding for item in data])

# Query
query = ["Photo of a monkey"]
query_embedding = np.array(
    embed_anything.embed_query(query, embedder=model)[0].embedding
)

# Calculate similarities
similarities = np.dot(embeddings, query_embedding)

# Get top 5 results
top_5_indices = np.argsort(similarities)[::-1][:5]

print("Top 5 most similar images:")
for i, idx in enumerate(top_5_indices, 1):
    print(f"{i}. {data[idx].text} (score: {similarities[idx]:.4f})")
```

## Using SigLip (Alternative to CLIP)

SigLip is a newer model that often performs better than CLIP:

```python
from embed_anything import EmbeddingModel

# Load SigLip model
model = EmbeddingModel.from_pretrained_hf(
    model_id="google/siglip-base-patch16-224"
)

# Use it the same way as CLIP
data = embed_anything.embed_image_directory("test_files", embedder=model)
```

## ResNet-18: Image Features and ImageNet Classification

ResNet-18 is an ImageNet classifier, not a contrastive image-text model. It is
useful when you need generic visual features or raw ImageNet logits, but its
embeddings are not aligned with text, so it cannot be used for natural-language
image search the way CLIP and SigLIP can.

### Load ResNet-18

```python
from embed_anything import EmbeddingModel

model = EmbeddingModel.from_pretrained_hf(model_id="microsoft/resnet-18")
print(model.supports_classification())  # True
```

For ResNet-18, EmbedAnything currently loads the Hugging Face safetensors
checkpoint (`model.safetensors`). `.bin` checkpoints and sharded safetensors
files are not supported for this architecture yet.

Feature-only `ResNetModel` checkpoints are also supported. They produce the
same 512-d embeddings, but `supports_classification()` returns `False`, and
`classify_image()` / `classify_images()` raise `ValueError` without decoding
the input image.

### Image features (`[batch_size, 512]`)

```python
from embed_anything import embed_image_directory

data = embed_image_directory("images/", model)
print(len(data[0].embedding))  # 512
```

Feature vectors are pooled ResNet-18 trunk outputs and are L2-normalized,
matching the existing embedding convention used for CLIP, SigLIP, and DINOv2.
They are not classifier probabilities.

### Classification logits (`[batch_size, 1000]`)

```python
logits = model.classify_image("images/cat.jpg")
print(len(logits))  # 1000

batch_logits = model.classify_images(
    ["images/cat.jpg", "images/dog.jpg"],
    batch_size=2,
)
print(len(batch_logits), len(batch_logits[0]))  # 2 1000
```

The returned values are raw logits. EmbedAnything does not apply softmax,
top-k selection, label conversion, or normalization. Apply those steps yourself
if you need probabilities or ImageNet labels. Models without a classifier head
raise `ValueError` from the classification APIs; this capability check happens
before the image is opened or decoded.

### Rust API

```rust
use embed_anything::embeddings::embed::{ClassifyImage, EmbedImage};
use embed_anything::embeddings::local::vision_encoder::VisionEncoderEmbedder;

let embedder =
    VisionEncoderEmbedder::from_pretrained_hf("microsoft/resnet-18", None, None)?;

// 512-dimensional, L2-normalized pooled features.
let data = embedder.embed_image("images/cat.jpg", None).await?;
let features = data.embedding.to_dense()?;

// 1000-dimensional raw ImageNet logits.
let logits = embedder.classify_image("images/cat.jpg")?;
# Ok::<(), anyhow::Error>(())
```

### Preprocessing

ResNet-18 follows the Hugging Face `ConvNextFeatureExtractor` configuration
stored in `preprocessor_config.json`. With the default `microsoft/resnet-18`
configuration (`size: 224`, `crop_pct: 0.875`):

- Resize the shortest edge to 256 while preserving aspect ratio. Resize
  geometry uses integer arithmetic, so the shorter edge is exactly 256.
- Center-crop to 224 x 224.
- Resample with Catmull-Rom (`resample: 3`, the bicubic family). This closely
  approximates Pillow BICUBIC, but it is not pixel-identical for non-identity
  resizes. The numerical regression tolerances account for this difference;
  a 256x256 identity resize does not exercise the resampler.
- Rescale pixel values to `[0, 1]`.
- Normalize with the ImageNet mean `[0.485, 0.456, 0.406]` and standard
  deviation `[0.229, 0.224, 0.225]`.

#### Processor configuration support

EmbedAnything supports the ConvNeXt-style processor subset used by ResNet
checkpoints:

- `do_resize`, `do_center_crop`, `do_rescale`, `do_normalize`, and
  `do_convert_rgb` must be `true` or omitted. Explicit `false` values and
  non-boolean values are rejected.
- `rescale_factor` must be `1/255` when present.
- A plain `size` (for example `224`) is treated as the final crop size, and
  `crop_pct` derives the shortest-edge resize (`224 / 0.875 = 256`).
- `size.shortest_edge` sets the resize target directly. `crop_size` sets the
  crop when present; otherwise an explicit `crop_pct` derives the crop, and a
  missing `crop_pct` means no center crop.
- Inconsistent `size`/`crop_size` values, conflicts between `crop_pct` and an
  explicit `size.shortest_edge`, missing sizes, and unsupported flags produce
  descriptive errors instead of being silently ignored.
- `resample` values map to nearest (`0`), Lanczos3 (`1`), triangle/bilinear
  (`2`), and Catmull-Rom (`3`).

Only deterministic center cropping and RGB output are supported. Processor
configurations that disable a required preprocessing step are rejected, and
random-crop options are outside the supported subset.

DINOv2 keeps its existing direct-resize preprocessing behavior.

### Current limitations

- Only the basic ResNet-18 layout (`depths=[2, 2, 2, 2]`, 512 output features)
  is implemented and validated. Other ResNet variants, including bottleneck
  ResNet-34/50/101/152 models, are rejected with an explicit unsupported-model
  error.
- ResNet-18 supports only an unsharded `model.safetensors`; `.bin` and sharded
  checkpoints are not implemented or tested.
- The classifier size is validated against the checkpoint and configuration,
  but `id2label` metadata is not returned by the API.
- ResNet features are generic ImageNet features. Use CLIP or SigLIP when you
  need a shared image-text embedding space for retrieval.
- Numerical regression checks selected feature and logit values against
  Hugging Face references with CPU/F32 tolerances. They are not a byte-exact
  parity guarantee, particularly for non-identity resizes where Catmull-Rom
  and Pillow BICUBIC differ.
- The Rust API is not fully backward-compatible: `VisionEncoderModel` gained a
  public `ResNet` variant, and `VisionEncoderEmbedder` gained public fields.
  Downstream exhaustive matches or external struct literals may need updates.

### Testing

Offline ResNet tests run without downloading a checkpoint:

```bash
cargo test -p embed_anything --lib models::resnet::tests
cargo test -p embed_anything --lib embeddings::local::vision_encoder::tests
python -m pytest tests/model_tests/test_resnet.py -q
```

The Python command runs the Hub error tests by default and skips only tests
that require the ResNet-18 or DINOv2 checkpoints. Set
`EMBEDANYTHING_RESNET18_INTEGRATION=1` to run those checkpoint tests.

The end-to-end ResNet-18 and vision regression tests are gated because they
require cached or downloadable model weights:

```bash
EMBEDANYTHING_RESNET18_INTEGRATION=1 cargo test -p embed_anything \
    --test resnet18_integration -- --nocapture
EMBEDANYTHING_VISION_REGRESSION=1 cargo test -p embed_anything \
    --test vision_regression -- --nocapture
EMBEDANYTHING_RESNET18_INTEGRATION=1 python -m pytest \
    tests/model_tests/test_resnet.py -q
```

The vision regression test loads DINOv2, CLIP, and SigLIP. Its selected-value
checks are baselines for the reviewed implementation with a documented
tolerance, not independent Hugging Face parity fixtures.

## Image-to-Image Search

You can also search for images similar to a reference image:

```python
import embed_anything
import numpy as np
from embed_anything import EmbeddingModel, WhichModel

# Load model
model = EmbeddingModel.from_pretrained_hf(
    model_id="openai/clip-vit-base-patch16"
)

# Embed all images
data = embed_anything.embed_image_directory("test_files", embedder=model)
embeddings = np.array([item.embedding for item in data])

# Embed a reference image (treat it as a query)
reference_image_path = "test_files/reference.jpg"
reference_data = embed_anything.embed_file(reference_image_path, embedder=model)
reference_embedding = np.array(reference_data[0].embedding)

# Find similar images
similarities = np.dot(embeddings, reference_embedding)
most_similar_idx = np.argmax(similarities)

print(f"Most similar to reference: {data[most_similar_idx].text}")
```

## Complete Example

``` python
--8<-- "examples/clip.py"
```

## Supported Models

EmbedAnything supports the following models for image search:

### CLIP Models
- `openai/clip-vit-base-patch32` - Fastest, smaller embeddings
- `openai/clip-vit-base-patch16` - Balanced performance (recommended)
- `openai/clip-vit-large-patch14-336` - Best quality, slower
- `openai/clip-vit-large-patch14` - High quality

### SigLip Models
- `google/siglip-base-patch16-224` - Modern alternative to CLIP
- `google/siglip-large-patch16-384` - Higher quality

### Local Feature / Classification Models
- `microsoft/resnet-18` - 512-d ImageNet features or 1000-d raw classification
  logits (safetensors only; not text-aligned)
- `facebook/dinov2-small` - Self-supervised 384-d image features (feature only)

## Performance Tips

1. **Model selection**: Use `clip-vit-base-patch16` for a good balance of speed and quality
2. **Batch processing**: Process multiple images in parallel
3. **GPU acceleration**: Install `embed-anything-gpu` for faster inference
4. **Normalize embeddings**: For cosine similarity, embeddings are automatically normalized

## Use Cases

- **Content moderation**: Find inappropriate images
- **Product search**: Search e-commerce catalogs
- **Photo organization**: Organize personal photo libraries
- **Visual search**: Find similar products or designs
- **Accessibility**: Describe images for visually impaired users