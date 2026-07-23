from .whisper_sync_node import WhisperSyncNode
from .avatar_gen_node import AvatarGenNode
from .upscaler_node import UpscalerNode

NODE_CLASS_MAPPINGS = {
    "WhisperSyncNode": WhisperSyncNode,
    "AvatarGenNode": AvatarGenNode,
    "UpscalerNode": UpscalerNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WhisperSyncNode": "Audio Whisper Sync",
    "AvatarGenNode": "Avatar Video Generator",
    "UpscalerNode": "Video Upscaler"
}
