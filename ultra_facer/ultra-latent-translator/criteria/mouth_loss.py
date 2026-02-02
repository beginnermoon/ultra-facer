import torch
import torch.nn as nn

# Define the MouthLoss class
class MouthLoss(nn.Module):
    def __init__(self, opts):
        super(MouthLoss, self).__init__()
        self.l1_loss = nn.L1Loss()
        # Combined mouth region coordinates (expanded upwards slightly)
        self.mouth_coords = {
            "mouth_region": (660, 800, 360, 660)  # (top, bottom, left, right)
        }
        self.opts = opts
    def forward(self, generated_image, target_image):
        # Extract the combined mouth region
        mouth_region_gen = generated_image[:, :, self.mouth_coords["mouth_region"][0]:self.mouth_coords["mouth_region"][1], self.mouth_coords["mouth_region"][2]:self.mouth_coords["mouth_region"][3]]
        mouth_region_target = target_image[:, :, self.mouth_coords["mouth_region"][0]:self.mouth_coords["mouth_region"][1], self.mouth_coords["mouth_region"][2]:self.mouth_coords["mouth_region"][3]]

        # Compute the L1 loss for the combined mouth region
        mouth_loss = self.l1_loss(mouth_region_gen, mouth_region_target)
        return mouth_loss