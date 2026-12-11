"""Single place that decides where tensors live.  TCD_DEVICE=cpu|cuda overrides."""
import os, torch
DEV = torch.device(os.environ.get('TCD_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu'))
