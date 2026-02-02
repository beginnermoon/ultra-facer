from torch.utils.data import Dataset
from PIL import Image
from utils import data_utils
import torch
import os
class InferenceDataset(Dataset):

    def __init__(self, root=None, paths_list=None, opts=None, transform=None, return_path=False, latent_path=None):
        if paths_list is None:
            self.paths = sorted(data_utils.make_dataset(root))
        else:
            self.paths = data_utils.make_dataset_from_paths_list(paths_list)
        self.transform = transform
        self.opts = opts
        self.return_path = return_path
        self.use_optimized_latent = latent_path is not None

        self.latent_path = latent_path
        self.file_basenames = [data_utils.get_file_basename(path) for path in self.paths]

        if os.path.isfile(latent_path):
            self.latent_dict = torch.load(latent_path)
            self.latent_from_folder = False
            print(f"Loaded optimized latents from file: {latent_path}")
        elif os.path.isdir(latent_path):
            self.latent_dict = None
            self.latent_from_folder = True
            print(f"Using latent folder: {latent_path}")
        else:
            raise ValueError(f"Invalid latent path: {latent_path}")

        # # Load optimized latent if provided
        # if self.use_optimized_latent:
        #     self.latent_dict = torch.load(latent_path)
        #     # Extract file basename to match with the latent key
        #     self.file_basenames = [data_utils.get_file_basename(path) for path in self.paths]
        #     print(f"Loaded optimized latents for {len(self.latent_dict)} images")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from_path = self.paths[index]
        from_im = Image.open(from_path)
        from_im = from_im.convert('RGB') if self.opts.label_nc == 0 else from_im.convert('L')
        if self.transform:
            from_im = self.transform(from_im)

        # Return the image, path, and optimized latent if available
        if self.use_optimized_latent:
            basename = self.file_basenames[index]
            if self.latent_from_folder:
                latent_file = os.path.join(self.latent_path, f"{basename}.pt")
                if os.path.exists(latent_file):
                    latent = torch.load(latent_file)['latent']
                else:
                    print(f"Warning: No latent file for {basename}")
                    latent = torch.zeros_like(self.opts.latent_avg) if hasattr(self.opts, 'latent_avg') else None
            else:
                if basename in self.latent_dict:
                    latent = self.latent_dict[basename]['latent']
                else:
                    print(f"Warning: No latent found for {basename}")
                    latent = torch.zeros_like(self.opts.latent_avg) if hasattr(self.opts, 'latent_avg') else None

            if self.return_path:
                return from_im, from_path, latent
            else:
                return from_im, latent

        # If not using optimized latent
        if self.return_path:
            return from_im, from_path
        else:
            return from_im
