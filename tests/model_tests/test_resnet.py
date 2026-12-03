"""ResNet-18 feature embedding and classification tests.

The tests that load `microsoft/resnet-18` are gated because they download the
checkpoint. Enable them with:

    EMBEDANYTHING_RESNET18_INTEGRATION=1 pytest tests/model_tests/test_resnet.py
"""

import math
import os
import shutil

import pytest

from embed_anything import EmbeddingModel, embed_file, embed_image_directory

RUN_INTEGRATION = os.getenv("EMBEDANYTHING_RESNET18_INTEGRATION") == "1"

requires_resnet = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="set EMBEDANYTHING_RESNET18_INTEGRATION=1 to run ResNet-18 integration tests",
)

MODEL_ID = "microsoft/resnet-18"
IMAGE = "test_files/clip/monkey1.jpg"
SECOND_IMAGE = "test_files/clip/dog1.jpg"
FEATURE_ONLY_MODEL_ID = "facebook/dinov2-small"


@pytest.fixture(scope="module")
def resnet_model() -> EmbeddingModel:
    return EmbeddingModel.from_pretrained_hf(model_id=MODEL_ID)


def _norm(values):
    return math.sqrt(sum(value * value for value in values))


def _assert_finite(values):
    assert all(math.isfinite(value) for value in values)


@requires_resnet
def test_load_and_capabilities(resnet_model):
    assert resnet_model is not None
    assert resnet_model.supports_classification() is True


@requires_resnet
def test_feature_embeddings_are_512d_and_l2_normalized(resnet_model, tmp_path):
    shutil.copy(IMAGE, tmp_path / "a.jpg")
    shutil.copy(SECOND_IMAGE, tmp_path / "b.jpg")

    data = embed_image_directory(str(tmp_path), resnet_model)
    assert len(data) == 2
    for item in data:
        values = item.embedding
        assert len(values) == 512
        _assert_finite(values)
        assert _norm(values) == pytest.approx(1.0, abs=1e-4)

    single = embed_file(IMAGE, resnet_model)
    assert len(single) == 1
    assert len(single[0].embedding) == 512
    matching = next(
        item
        for item in data
        if item.metadata and item.metadata["file_name"].endswith("a.jpg")
    )
    assert single[0].embedding == pytest.approx(matching.embedding, abs=1e-5)


@requires_resnet
def test_classification_logits_are_raw_1000d(resnet_model):
    logits = resnet_model.classify_image(IMAGE)
    assert len(logits) == 1000
    _assert_finite(logits)
    assert any(value < 0.0 or value > 1.0 for value in logits)
    assert abs(_norm(logits) - 1.0) > 1e-2

    repeated = resnet_model.classify_image(IMAGE)
    assert repeated == pytest.approx(logits, abs=1e-6)

    batch = resnet_model.classify_images([IMAGE, SECOND_IMAGE], batch_size=2)
    assert len(batch) == 2
    for row in batch:
        assert len(row) == 1000
        _assert_finite(row)
    assert batch[0] == pytest.approx(logits, abs=1e-5)


@requires_resnet
def test_invalid_arguments_raise_value_error(resnet_model):
    with pytest.raises(ValueError):
        resnet_model.classify_images([IMAGE], batch_size=0)

    with pytest.raises(ValueError):
        resnet_model.classify_image("test_files/does-not-exist.jpg")


def test_unsupported_architecture_raises_value_error():
    with pytest.raises(ValueError) as error:
        EmbeddingModel.from_pretrained_hf(model_id="google/vit-base-patch16-224")
    message = str(error.value)
    assert "Failed to load Hugging Face model" in message
    assert "google/vit-base-patch16-224" in message


def test_invalid_model_identifier_raises_value_error():
    with pytest.raises(ValueError) as error:
        EmbeddingModel.from_pretrained_hf(
            model_id="patchscout/definitely-not-a-real-model-197"
        )
    assert "Failed to load Hugging Face model" in str(error.value)


@requires_resnet
def test_feature_only_model_rejects_classification_before_image_load():
    model = EmbeddingModel.from_pretrained_hf(model_id=FEATURE_ONLY_MODEL_ID)
    assert model.supports_classification() is False

    # The classifier-support check must happen before image decoding, so an
    # invalid path still produces the classifier error rather than a file error.
    with pytest.raises(ValueError) as error:
        model.classify_image("test_files/does-not-exist.jpg")
    message = str(error.value)
    assert "does not expose classification logits" in message
    assert "failed to open image" not in message
