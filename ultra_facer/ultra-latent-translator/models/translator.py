import torch
import torch.nn as nn
from torchsummary import summary

class LatentTranslator(nn.Module):
    def __init__(self, input_shape, output_shape):
        super(LatentTranslator, self).__init__()
        hidden_dim = input_shape[0] * input_shape[1]  # TODO: REmove this
        self.flatten = nn.Flatten()
        self.layer1 = nn.Linear(input_shape[0] * input_shape[1] + 1, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, output_shape[0] * output_shape[1])
        self.activation = nn.ReLU()
        self.unflatten = nn.Unflatten(1, output_shape)

    def forward(self, x, target_ages):
        x = self.flatten(x)
        target_ages = target_ages.unsqueeze(1)
        x = torch.cat((x, target_ages), dim=1) 
        x = self.activation(self.layer1(x))
        x = self.activation(self.layer2(x))
        x = self.output_layer(x)
        x = self.unflatten(x)
        return x

## Define the dimensions
# input_shape = (18, 512)
# output_shape = (18, 512)
#
## Instantiate the model
# model = LatentTranslator(input_shape, output_shape)
#
## Print the summary with the appropriate input size
# summary(model, input_shape)
#
