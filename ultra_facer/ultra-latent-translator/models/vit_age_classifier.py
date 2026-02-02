import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel

class VITAgeClassifier(nn.Module):
    def __init__(self, pretrained_model_name='nateraw/vit-age-classifier'):
        super(VITAgeClassifier, self).__init__()

        # Load pretrained ViT model
        self.vit = ViTModel.from_pretrained(pretrained_model_name)

        # Get ViT's hidden size (usually 768 for base models)
        hidden_size = self.vit.config.hidden_size

        # ResNet-style age prediction layers
        self.age_predictor = nn.Sequential(
            nn.Linear(hidden_size, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(1024, 101)  # 101 age classes (0-100)
        )

    def forward(self, x):
        out = {}

        # Ensure input is properly sized (224x224 is ViT's standard input size)
        if x.size(-1) != 224 or x.size(-2) != 224:
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)

        # Ensure the input tensor has the correct shape [B, C, H, W] where C = 3
        if x.size(1) != 3:  # If channels are not in the second dimension
            x = x.permute(0, 3, 1, 2)  # Convert from [B, H, W, C] to [B, C, H, W]

        # Get ViT features
        vit_outputs = self.vit(pixel_values=x)
        features = vit_outputs.pooler_output  # [batch_size, hidden_size]

        # Predict age logits using ResNet-style layers
        age_logits = self.age_predictor(features)

        # Match output format expected by aging loss
        out['fc8'] = age_logits

        return out

    def get_predicted_age(self, age_logits):
        """
        Convert age logits to actual age predictions
        """
        age_probs = F.softmax(age_logits, dim=1)
        predicted_ages = torch.zeros(age_logits.size(0)).type_as(age_probs)

        for i in range(age_logits.size(0)):
            for j in range(age_logits.size(1)):
                predicted_ages[i] += j * age_probs[i][j]

        return predicted_ages
