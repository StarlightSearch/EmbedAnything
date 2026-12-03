//! Gated regression tests for the existing local vision encoders.
//!
//! These tests download public checkpoints, so they only run when
//! `EMBEDANYTHING_VISION_REGRESSION=1` is set.
//!
//! ```text
//! EMBEDANYTHING_VISION_REGRESSION=1 cargo test -p embed_anything \
//!     --test vision_regression -- --nocapture
//! ```

#![allow(clippy::excessive_precision)]

use std::path::PathBuf;

use embed_anything::embeddings::embed::{EmbedImage, Embedder};
use embed_anything::embeddings::local::vision_encoder::VisionEncoderEmbedder;

fn enabled() -> bool {
    std::env::var("EMBEDANYTHING_VISION_REGRESSION").as_deref() == Ok("1")
}

fn test_image() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test_files/clip/monkey1.jpg")
}

fn second_test_image() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test_files/clip/dog1.jpg")
}

fn l2_norm(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}

fn assert_embedding(values: &[f32], expected_dim: usize, label: &str) {
    assert_eq!(values.len(), expected_dim, "{label} dimension changed");
    assert!(
        values.iter().all(|value| value.is_finite()),
        "{label} contains a non-finite value"
    );
    assert!(
        (l2_norm(values) - 1.0).abs() < 1e-4,
        "{label} is not L2-normalized: norm={}",
        l2_norm(values)
    );
}

fn assert_first_values(values: &[f32], expected: &[f32; 8], label: &str) {
    for (index, expected_value) in expected.iter().enumerate() {
        assert!(
            (values[index] - expected_value).abs() <= 0.003,
            "{label}[{index}] was {}, expected {expected_value}",
            values[index]
        );
    }
}

#[test]
fn existing_vision_encoders_regression() {
    if !enabled() {
        eprintln!(
            "skipping vision regression tests; set EMBEDANYTHING_VISION_REGRESSION=1 to run them"
        );
        return;
    }

    let image = test_image();
    assert!(image.exists(), "test image does not exist: {image:?}");
    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");

    // DINOv2 goes through the refactored VisionEncoderEmbedder.
    let dino = VisionEncoderEmbedder::from_pretrained_hf("facebook/dinov2-small", None, None)
        .expect("failed to load facebook/dinov2-small");
    let dino_embedding = runtime
        .block_on(dino.embed_image(&image, None))
        .expect("DINOv2 embedding failed");
    let dino_values = dino_embedding
        .embedding
        .to_dense()
        .expect("DINOv2 output was not dense");
    assert_embedding(&dino_values, 384, "DINOv2 embedding");
    assert_first_values(
        &dino_values,
        &[
            -0.084346697,
            -0.063208766,
            0.036466569,
            0.003784545,
            -0.031902168,
            0.012738691,
            0.039529838,
            -0.036308803,
        ],
        "DINOv2",
    );

    // CLIP and SigLIP go through the unchanged ClipEmbedder path.
    for (model_id, expected_dim, expected_first) in [
        (
            "openai/clip-vit-base-patch32",
            512usize,
            [
                0.012538602,
                -0.001420025,
                -0.033778172,
                -0.029291950,
                -0.032302786,
                -0.000477018,
                0.013690800,
                0.033754595,
            ],
        ),
        (
            "google/siglip-base-patch16-224",
            768usize,
            [
                -0.014930750,
                -0.016458262,
                0.006248492,
                -0.028387383,
                -0.005330402,
                -0.023618961,
                -0.041035485,
                -0.003585086,
            ],
        ),
    ] {
        let embedder = Embedder::from_pretrained_hf(model_id, None, None, None, None)
            .unwrap_or_else(|error| panic!("failed to load `{model_id}`: {error:#}"));
        let embedding = runtime
            .block_on(embedder.embed_image(&image, None))
            .unwrap_or_else(|error| panic!("`{model_id}` embedding failed: {error:#}"));
        let values = embedding
            .embedding
            .to_dense()
            .unwrap_or_else(|error| panic!("`{model_id}` output was not dense: {error:#}"));
        assert_embedding(&values, expected_dim, model_id);
        assert_first_values(&values, &expected_first, model_id);

        let batch = runtime
            .block_on(embedder.embed_image_batch(&[image.clone(), second_test_image()], Some(2)))
            .unwrap_or_else(|error| panic!("`{model_id}` batch embedding failed: {error:#}"));
        assert_eq!(batch.len(), 2);
        let first = batch[0]
            .embedding
            .to_dense()
            .unwrap_or_else(|error| panic!("`{model_id}` batch output was not dense: {error:#}"));
        let second = batch[1]
            .embedding
            .to_dense()
            .unwrap_or_else(|error| panic!("`{model_id}` batch output was not dense: {error:#}"));
        for (left, right) in first.iter().zip(&values) {
            assert!((left - right).abs() <= 1e-4);
        }
        assert!(
            (first[0] - second[0]).abs() > 1e-3,
            "`{model_id}` batch rows should differ for distinct images"
        );
    }

    let dino_batch = runtime
        .block_on(dino.embed_image_batch(&[image.clone(), second_test_image()], Some(2)))
        .expect("DINOv2 batch embedding failed");
    assert_eq!(dino_batch.len(), 2);
    let dino_first = dino_batch[0]
        .embedding
        .to_dense()
        .expect("DINOv2 batch output was not dense");
    let dino_second = dino_batch[1]
        .embedding
        .to_dense()
        .expect("DINOv2 batch output was not dense");
    for (left, right) in dino_first.iter().zip(&dino_values) {
        assert!((left - right).abs() <= 1e-4);
    }
    assert!(
        (dino_first[0] - dino_second[0]).abs() > 1e-3,
        "DINOv2 batch rows should differ for distinct images"
    );
}
