import torch
import torch.nn as nn

# Define the EyeLoss class
class EyeLoss(nn.Module):
    def __init__(self, opts):
        super(EyeLoss, self).__init__()
        self.l1_loss = nn.L1Loss()
        # Combined eye region coordinates (expanded upwards slightly)
        self.eye_coords = {
            "eye_region": (420, 530, 280, 730)  # (top, bottom, left, right)
        }
        self.opts = opts
    def forward(self, generated_image, target_image):
        # Extract the combined eye region
        eye_region_gen = generated_image[:, :, self.eye_coords["eye_region"][0]:self.eye_coords["eye_region"][1], self.eye_coords["eye_region"][2]:self.eye_coords["eye_region"][3]]
        eye_region_target = target_image[:, :, self.eye_coords["eye_region"][0]:self.eye_coords["eye_region"][1], self.eye_coords["eye_region"][2]:self.eye_coords["eye_region"][3]]

        # Compute the L1 loss for the combined eye region
        eye_loss = self.l1_loss(eye_region_gen, eye_region_target)
        return eye_loss

