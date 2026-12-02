"""Quantization engine on nvidia-modelopt; importing it applies the modelopt workarounds."""

from autoware_ml.quantization.core import modelopt as _modelopt_workarounds  # noqa: F401
