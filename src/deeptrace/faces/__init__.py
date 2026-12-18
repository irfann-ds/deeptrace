"""Face pipeline: detect, crop and sample faces from images and videos."""

from deeptrace.faces.crop import crop_face
from deeptrace.faces.detector import FaceDetector
from deeptrace.faces.pipeline import CropSettings, extract_faces
from deeptrace.faces.types import Face, FaceCrop

__all__ = ["CropSettings", "Face", "FaceCrop", "FaceDetector", "crop_face", "extract_faces"]
