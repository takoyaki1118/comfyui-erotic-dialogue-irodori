"""comfyui-erotic-dialogue-irodori

日本語セリフ生成（JSONテンプレート抽選・LLM不使用）と
Irodori-TTS v5-Small 音声合成を組み合わせたComfyUIカスタムノード。
"""
from .nodes import (
    EroticDialogueIrodoriExtension,
    EroticDialogueJA,
    EroticDialogueVoiceJA,
    GeneratedAudioReferencePicker,
    IrodoriTTSGenerateSlim,
    comfy_entrypoint,
)

NODE_CLASS_MAPPINGS = {
    "EroticDialogueJA": EroticDialogueJA,
    "IrodoriTTSGenerateSlim": IrodoriTTSGenerateSlim,
    "EroticDialogueVoiceJA": EroticDialogueVoiceJA,
    "GeneratedAudioReferencePicker": GeneratedAudioReferencePicker,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "EroticDialogueJA": "Erotic Dialogue (JA)",
    "IrodoriTTSGenerateSlim": "Irodori TTS Generate (Slim)",
    "EroticDialogueVoiceJA": "Erotic Dialogue Voice (JA)",
    "GeneratedAudioReferencePicker": "Generated Audio Reference Picker",
}

WEB_DIRECTORY = "./web"

__all__ = ["comfy_entrypoint", "EroticDialogueIrodoriExtension",
           "NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
