from .whisper_adapter import WhisperAudioEncoder, WhisperAdapter

# Register Whisper to the generic framework registry
from ..core.registry import AudioEncoderRegistry

# Re-export for backward compatibility
__all__ = ["WhisperAudioEncoder", "WhisperAdapter"]

# Auto-register if not already done
def _register_encoders():
    try:
        AudioEncoderRegistry.register("whisper-large-v3")(WhisperAudioEncoder)
    except Exception:
        pass  # Already registered

_register_encoders()
