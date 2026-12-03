//! Gated integration tests for the ResNet-18 vision backend.
//!
//! These tests download `microsoft/resnet-18` from the Hugging Face Hub, so they
//! are skipped unless `EMBEDANYTHING_RESNET18_INTEGRATION=1` is set.
//!
//! Run with:
//!
//! ```text
//! EMBEDANYTHING_RESNET18_INTEGRATION=1 cargo test -p embed_anything \
//!     --test resnet18_integration -- --nocapture
//! ```

#![allow(clippy::excessive_precision)]

use std::cmp::Ordering;
use std::path::PathBuf;

use embed_anything::embeddings::embed::EmbedImage;
use embed_anything::embeddings::local::vision_encoder::VisionEncoderEmbedder;

fn integration_enabled() -> bool {
    std::env::var("EMBEDANYTHING_RESNET18_INTEGRATION").as_deref() == Ok("1")
}

fn test_image() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test_files/clip/monkey1.jpg")
}

fn second_test_image() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../test_files/clip/dog1.jpg")
}

fn top5(values: &[f32]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..values.len()).collect();
    indices.sort_by(|left, right| {
        values[*right]
            .partial_cmp(&values[*left])
            .unwrap_or(Ordering::Equal)
    });
    indices.truncate(5);
    indices
}

fn l2_norm(values: &[f32]) -> f32 {
    values.iter().map(|value| value * value).sum::<f32>().sqrt()
}

fn assert_finite(values: &[f32], label: &str) {
    assert!(
        values.iter().all(|value| value.is_finite()),
        "{label} contains a non-finite value"
    );
}

#[test]
fn resnet18_feature_and_classification_paths() {
    if !integration_enabled() {
        eprintln!(
            "skipping ResNet-18 integration test; set EMBEDANYTHING_RESNET18_INTEGRATION=1 to run it"
        );
        return;
    }

    let image = test_image();
    assert!(image.exists(), "test image does not exist: {image:?}");

    let embedder = VisionEncoderEmbedder::from_pretrained_hf("microsoft/resnet-18", None, None)
        .expect("failed to load microsoft/resnet-18");

    assert_eq!(embedder.feature_dim, 512);
    assert_eq!(embedder.num_classes, Some(1000));
    assert!(embedder.supports_classification());

    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");

    // Feature embeddings: [512], finite, and L2-normalized.
    let single_embedding = runtime
        .block_on(embedder.embed_image(&image, None))
        .expect("single-image feature extraction failed");
    let single_features = single_embedding
        .embedding
        .to_dense()
        .expect("feature output was not a dense vector");
    assert_eq!(single_features.len(), 512);
    assert_finite(&single_features, "feature embedding");
    assert!(
        (l2_norm(&single_features) - 1.0).abs() < 1e-5,
        "feature embedding is not L2-normalized: norm={}",
        l2_norm(&single_features)
    );

    // Batch features and single-image features should agree.
    let batch_embeddings = runtime
        .block_on(embedder.embed_image_batch(&[image.clone(), image.clone()], Some(2)))
        .expect("batch feature extraction failed");
    assert_eq!(batch_embeddings.len(), 2);
    for data in &batch_embeddings {
        let values = data
            .embedding
            .to_dense()
            .expect("batch feature output was not dense");
        assert_eq!(values.len(), 512);
        assert_finite(&values, "batch feature embedding");
        assert!((l2_norm(&values) - 1.0).abs() < 1e-5);
        for (left, right) in values.iter().zip(&single_features) {
            assert!((left - right).abs() <= 1e-6);
        }
    }

    // Raw classification logits: [1000], finite, not normalized.
    let single_logits = embedder
        .classify_image(&image)
        .expect("single-image classification failed");
    assert_eq!(single_logits.len(), 1000);
    assert_finite(&single_logits, "classification logits");
    assert!(
        single_logits
            .iter()
            .any(|value| *value < 0.0 || *value > 1.0),
        "classification logits look normalized or squashed into [0, 1]"
    );
    assert!(
        (l2_norm(&single_logits) - 1.0).abs() > 1e-2,
        "classification logits unexpectedly have unit L2 norm"
    );

    // Repeated inference is deterministic on CPU.
    let repeated_logits = embedder
        .classify_image(&image)
        .expect("repeated classification failed");
    for (left, right) in single_logits.iter().zip(&repeated_logits) {
        assert!((left - right).abs() <= 1e-6);
    }

    // Batch logits and single-image logits should agree.
    let batch_logits = embedder
        .classify_images(&[image.clone(), image.clone()], Some(2))
        .expect("batch classification failed");
    assert_eq!(batch_logits.len(), 2);
    for logits in &batch_logits {
        assert_eq!(logits.len(), 1000);
        assert_finite(logits, "batch classification logits");
        let max_diff = logits
            .iter()
            .zip(&single_logits)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        eprintln!("max single-vs-batch logit difference: {max_diff}");
        assert!(
            max_diff <= 1e-4,
            "single and batch logits differ by {max_diff}, expected <= 1e-4"
        );
    }

    // Invalid batch size and missing files return errors rather than panicking.
    let zero_batch = embedder.classify_images(std::slice::from_ref(&image), Some(0));
    assert!(zero_batch.is_err());
    assert!(zero_batch.unwrap_err().to_string().contains("batch_size"));

    let missing = embedder.classify_image("definitely-missing-image.jpg");
    assert!(missing.is_err());
    assert!(missing
        .unwrap_err()
        .to_string()
        .contains("failed to open image"));
}

#[test]
fn resnet18_numerical_regression_on_non_identity_images() {
    if !integration_enabled() {
        eprintln!(
            "skipping ResNet-18 numerical regression; set EMBEDANYTHING_RESNET18_INTEGRATION=1 to run it"
        );
        return;
    }

    // Reference values were generated with PyTorch 2.15.0+cpu / Transformers
    // 5.25.1 using the same committed images and the HF ConvNext image
    // processor. These are non-identity resizes, so the selected-value
    // tolerances below cover the known Catmull-Rom vs Pillow BICUBIC
    // difference. Measured max differences in the audit were 0.00064 for
    // normalized features and 0.049 for logits; the tolerances are deliberately
    // looser for CPU/F32 portability.
    const FEATURE_INDICES: [usize; 13] = [0, 1, 2, 3, 4, 5, 6, 7, 100, 200, 300, 400, 500];
    const LOGIT_INDICES: [usize; 11] = [0, 1, 2, 3, 4, 5, 6, 7, 100, 500, 999];
    const MONKEY_TOP5: [usize; 5] = [370, 371, 372, 373, 374];
    const DOG_TOP5: [usize; 5] = [207, 208, 200, 852, 216];
    const MONKEY_FEATURES: [f32; 13] = [
        0.006181295,
        0.015917970,
        0.054024562,
        0.001017270,
        0.019627376,
        0.018836742,
        0.090386853,
        0.007574675,
        0.022686766,
        0.014241386,
        0.052010637,
        0.017140001,
        0.013525787,
    ];
    const DOG_FEATURES: [f32; 13] = [
        0.091480426,
        0.051772367,
        0.033422731,
        0.027176851,
        0.022691617,
        0.008372948,
        0.010139920,
        0.112887464,
        0.099784292,
        0.019729177,
        0.026839245,
        0.070538364,
        0.002432531,
    ];
    const MONKEY_LOGITS: [f32; 11] = [
        1.351331234,
        -2.470958233,
        -2.017657280,
        -2.191392422,
        -1.385440469,
        -2.016470671,
        -3.783277988,
        -1.350167632,
        -3.200181484,
        -2.133994102,
        -1.944787621,
    ];
    const DOG_LOGITS: [f32; 11] = [
        -0.966153562,
        -0.088874817,
        -3.633285999,
        -5.043808460,
        -1.292213798,
        -2.232762337,
        -3.892672539,
        0.058403086,
        -1.073083758,
        -3.631520748,
        1.322431326,
    ];

    let monkey = test_image();
    let dog = second_test_image();
    assert!(monkey.exists(), "monkey test image is missing");
    assert!(dog.exists(), "dog test image is missing");

    let embedder = VisionEncoderEmbedder::from_pretrained_hf("microsoft/resnet-18", None, None)
        .expect("failed to load microsoft/resnet-18");
    let runtime = tokio::runtime::Runtime::new().expect("failed to create tokio runtime");

    let monkey_embedding = runtime
        .block_on(embedder.embed_image(&monkey, None))
        .expect("monkey feature extraction failed");
    let monkey_features = monkey_embedding
        .embedding
        .to_dense()
        .expect("monkey features were not dense");
    let dog_embedding = runtime
        .block_on(embedder.embed_image(&dog, None))
        .expect("dog feature extraction failed");
    let dog_features = dog_embedding
        .embedding
        .to_dense()
        .expect("dog features were not dense");

    for (features, expected) in [
        (&monkey_features, &MONKEY_FEATURES),
        (&dog_features, &DOG_FEATURES),
    ] {
        assert_eq!(features.len(), 512);
        assert_finite(features, "numerical-regression features");
        for (index, expected_value) in FEATURE_INDICES.iter().zip(expected) {
            assert!(
                (features[*index] - expected_value).abs() <= 0.01,
                "feature[{index}] was {}, expected {expected_value}",
                features[*index]
            );
        }
    }

    let monkey_logits = embedder
        .classify_image(&monkey)
        .expect("monkey classification failed");
    let dog_logits = embedder
        .classify_image(&dog)
        .expect("dog classification failed");
    assert_eq!(top5(&monkey_logits), MONKEY_TOP5.to_vec());
    assert_eq!(top5(&dog_logits), DOG_TOP5.to_vec());
    for (logits, expected) in [(&monkey_logits, &MONKEY_LOGITS), (&dog_logits, &DOG_LOGITS)] {
        assert_eq!(logits.len(), 1000);
        assert_finite(logits, "numerical-regression logits");
        for (index, expected_value) in LOGIT_INDICES.iter().zip(expected) {
            assert!(
                (logits[*index] - expected_value).abs() <= 0.15,
                "logit[{index}] was {}, expected {expected_value}",
                logits[*index]
            );
        }
    }

    let batch_features = runtime
        .block_on(embedder.embed_image_batch(&[monkey.clone(), dog.clone()], Some(2)))
        .expect("batch feature extraction failed");
    assert_eq!(batch_features.len(), 2);
    let batch_feature_rows = batch_features
        .iter()
        .map(|data| data.embedding.to_dense().expect("batch features dense"))
        .collect::<Vec<_>>();
    for (row, single) in [
        (&batch_feature_rows[0], &monkey_features),
        (&batch_feature_rows[1], &dog_features),
    ] {
        for (left, right) in row.iter().zip(single) {
            assert!((left - right).abs() <= 1e-4);
        }
    }
    assert!(
        (batch_feature_rows[0][0] - batch_feature_rows[1][0]).abs() > 1e-3,
        "batch feature rows should differ for distinct images"
    );

    let batch_logits = embedder
        .classify_images(&[monkey, dog], Some(2))
        .expect("batch classification failed");
    assert_eq!(batch_logits.len(), 2);
    for (row, single) in [
        (&batch_logits[0], &monkey_logits),
        (&batch_logits[1], &dog_logits),
    ] {
        for (left, right) in row.iter().zip(single) {
            assert!((left - right).abs() <= 1e-4);
        }
    }
}
