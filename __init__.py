"""ComfyUI-native components for the paired TaoMate RefVSR 1550-raw weights."""

from .upsampler import TaoMateUpsamplerLoader
from .video import TaoMateVSRPrepare, TaoMateVSRLatentPrepare, TaoMateVSRConditioning, TaoMateVSRFinish
from .sampling import TaoMateVSRSampling, TaoMateVSRScheduler

WEB_DIRECTORY = "./web"

NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (
    TaoMateUpsamplerLoader, TaoMateVSRPrepare, TaoMateVSRLatentPrepare, TaoMateVSRConditioning,
    TaoMateVSRSampling, TaoMateVSRScheduler, TaoMateVSRFinish,
)}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TaoMateUpsamplerLoader": "TaoMate · Load H3 Latent Upscale Model",
    "TaoMateVSRPrepare": "TaoMate · H3 Video Encode (24 fps)",
    "TaoMateVSRLatentPrepare": "TaoMate · H3 Latent Prepare (2nd Pass)",
    "TaoMateVSRConditioning": "TaoMate · H3 Reference Conditioning",
    "TaoMateVSRSampling": "TaoMate · H3 Sampling Inputs",
    "TaoMateVSRScheduler": "TaoMate · Sigma Scheduler",
    "TaoMateVSRFinish": "TaoMate · Crop and Restore Audio",
}
