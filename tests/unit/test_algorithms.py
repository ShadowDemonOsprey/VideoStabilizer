import pytest
import numpy as np
import cv2
from unittest.mock import Mock, patch, MagicMock

from videostabilizer.algorithms.traditional import TraditionalStabilizer, TraditionalConfig
from videostabilizer.algorithms.registry import get_algorithm, list_algorithms, create_default_config
from videostabilizer.core.types import AlgorithmType, StabilizationMetrics


class TestTraditionalConfig:
    def test_default_config(self):
        config = TraditionalConfig()
        assert config.feature_detector == "ORB"
        assert config.max_features == 2000
        assert config.match_ratio == 0.75
        assert config.smoothing_method == "gaussian"

    def test_custom_config(self):
        config = TraditionalConfig(feature_detector="SIFT", max_features=5000)
        assert config.feature_detector == "SIFT"
        assert config.max_features == 5000


class TestTraditionalStabilizer:
    @pytest.fixture
    def stabilizer(self):
        return TraditionalStabilizer({"feature_detector": "ORB", "max_features": 100})

    @pytest.fixture
    def sample_frames(self):
        """Create synthetic test frames"""
        frames = []
        for i in range(10):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            # Add some features
            cv2.circle(frame, (100 + i * 2, 120), 10, (255, 255, 255), -1)
            cv2.rectangle(frame, (200, 80), (250, 160), (255, 255, 255), 2)
            frames.append(frame)
        return frames

    def test_initialize(self, stabilizer):
        stabilizer.initialize()
        assert stabilizer._detector is not None
        assert stabilizer._matcher is not None

    def test_algorithm_type(self, stabilizer):
        assert stabilizer.algorithm_type == AlgorithmType.TRADITIONAL
        assert "Traditional" in stabilizer.name

    def test_extract_features(self, stabilizer, sample_frames):
        stabilizer.initialize()
        frame = sample_frames[0]
        kp, des = stabilizer._extract_features(frame)
        assert len(kp) > 0
        assert des is not None

    def test_estimate_motion(self, stabilizer, sample_frames):
        stabilizer.initialize()
        transforms = stabilizer.estimate_motion(sample_frames)
        assert len(transforms) == len(sample_frames)
        assert all(t.shape == (3, 3) for t in transforms)
        # First transform should be identity
        np.testing.assert_array_almost_equal(transforms[0], np.eye(3))

    def test_smooth_trajectory(self, stabilizer):
        stabilizer.initialize()
        # Create simple trajectory with noise
        transforms = [np.eye(3, dtype=np.float32)]
        for i in range(1, 20):
            t = np.eye(3, dtype=np.float32)
            t[0, 2] = i * 0.5 + np.random.normal(0, 0.1)
            t[1, 2] = np.sin(i * 0.3) * 2 + np.random.normal(0, 0.1)
            transforms.append(t)
        
        smoothed = stabilizer.smooth_trajectory(transforms, strength=0.8)
        assert len(smoothed) == len(transforms)
        # Smoothed should have less variance
        orig_x = [t[0, 2] for t in transforms[1:]]
        smooth_x = [t[0, 2] for t in smoothed[1:]]
        assert np.var(smooth_x) < np.var(orig_x)

    def test_apply_stabilization(self, stabilizer, sample_frames):
        stabilizer.initialize()
        transforms = stabilizer.estimate_motion(sample_frames)
        smoothed = stabilizer.smooth_trajectory(transforms, strength=0.8)
        result = stabilizer.apply_stabilization(sample_frames, smoothed, crop_factor=0.1)
        
        assert isinstance(result, StabilizationMetrics.__bases__[0])  # StabilizationResult
        assert len(result.frames) == len(sample_frames)
        assert result.crop_region[2] > 0  # width > 0
        assert result.crop_region[3] > 0  # height > 0
        assert 0 <= result.metrics.crop_ratio <= 1

    def test_full_process(self, stabilizer, sample_frames):
        stabilizer.initialize()
        result = stabilizer.process(
            sample_frames,
            strength=0.8,
            crop_factor=0.1,
        )
        assert len(result.frames) == len(sample_frames)
        assert result.metrics.processing_fps >= 0


class TestAlgorithmRegistry:
    def test_list_algorithms(self):
        algos = list_algorithms()
        assert AlgorithmType.TRADITIONAL in algos
        assert AlgorithmType.HYBRID in algos
        assert AlgorithmType.RAFT in algos

    def test_get_traditional_algorithm(self):
        algo = get_algorithm(AlgorithmType.TRADITIONAL)
        assert algo is not None
        assert algo.algorithm_type == AlgorithmType.TRADITIONAL

    def test_get_hybrid_algorithm(self):
        algo = get_algorithm(AlgorithmType.HYBRID)
        assert algo is not None
        assert algo.algorithm_type == AlgorithmType.HYBRID

    def test_unknown_algorithm(self):
        with pytest.raises(ValueError):
            get_algorithm("unknown_algorithm")

    def test_default_configs(self):
        for algo_type in [AlgorithmType.TRADITIONAL, AlgorithmType.HYBRID, AlgorithmType.RAFT]:
            config = create_default_config(algo_type)
            assert isinstance(config, dict)


class TestHomographyEstimation:
    def test_estimate_affine_partial_2d(self):
        """Test that OpenCV's estimateAffinePartial2D works correctly"""
        # Create known transform
        src = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
        dst = src + np.array([10, 5], dtype=np.float32)  # Pure translation
        
        transform, inliers = cv2.estimateAffinePartial2D(
            src.reshape(-1, 1, 2),
            dst.reshape(-1, 1, 2),
            method=cv2.RANSAC,
        )
        
        assert transform is not None
        assert transform.shape == (2, 3)
        # Check translation
        np.testing.assert_allclose(transform[0, 2], 10, atol=1)
        np.testing.assert_allclose(transform[1, 2], 5, atol=1)