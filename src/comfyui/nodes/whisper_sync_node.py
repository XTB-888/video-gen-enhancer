"""
ComfyUI Node: Audio Whisper Sync
================================
Extracts and visualizes audio features from Whisper
for lip synchronization analysis.
"""

import numpy as np
import torch
import librosa


class WhisperSyncNode:
    """
    ComfyUI node for Whisper audio feature extraction.
    """
    
    CATEGORY = "LTX Avatar"
    RETURN_TYPES = ("AUDIO_FEATURES", "FLOAT")
    RETURN_NAMES = ("audio_features", "sync_score")
    FUNCTION = "extract_features"
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio_path": ("STRING", {"default": ""}),
                "model_size": (["tiny", "base", "small", "medium", "large-v3"], {"default": "large-v3"}),
            },
            "optional": {
                "sample_rate": ("INT", {"default": 16000, "min": 8000, "max": 48000}),
            }
        }
    
    def extract_features(self, audio_path, model_size="large-v3", sample_rate=16000):
        """Extract audio features and compute sync readiness score."""
        try:
            import whisper
            
            # Load audio
            audio, sr = librosa.load(audio_path, sr=sample_rate)
            
            # Load model
            model = whisper.load_model(model_size)
            
            # Extract features
            audio_tensor = whisper.pad_or_trim(audio)
            mel = whisper.log_mel_spectrogram(audio_tensor).unsqueeze(0)
            
            with torch.no_grad():
                features = model.encoder(mel)
            
            # Compute sync score based on audio quality
            # Higher energy in speech frequencies = better sync potential
            energy = np.abs(audio).mean()
            sync_score = min(energy * 10, 1.0)
            
            return (features, sync_score)
            
        except Exception as e:
            print(f"Whisper sync error: {e}")
            return (None, 0.0)
