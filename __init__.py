"""ComfyUI-native components for the paired TaoMate RefVSR 1550-raw weights."""

from .upsampler import TaoMateUpsamplerLoader
from .video import TaoMateVSRPrepare, TaoMateVSRConditioning, TaoMateVSRFinish
from .sampling import TaoMateVSRSampling

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    TaoMateUpsamplerLoader, TaoMateVSRPrepare, TaoMateVSRConditioning,
    TaoMateVSRSampling, TaoMateVSRFinish,
)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TaoMateUpsamplerLoader": "TaoMate · Load H3 Latent Upscale Model",
    "TaoMateVSRPrepare": "TaoMate · H3 Video Encode (24 fps)",
    "TaoMateVSRConditioning": "TaoMate · H3 Reference Conditioning",
    "TaoMateVSRSampling": "TaoMate · H3 Sampling Inputs",
    "TaoMateVSRFinish": "TaoMate · Crop and Restore Audio",
}
