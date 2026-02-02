from torch.utils.data import Dataset
from PIL import Image
import torch
from utils import data_utils
import os

class ImagesDataset(Dataset):
    def __init__(self, source_root, target_root, opts, target_transform=None, source_transform=None, latent_path=None):
        self.source_paths = sorted(data_utils.make_dataset(source_root))
        self.target_paths = sorted(data_utils.make_dataset(target_root))
        self.source_transform = source_transform
        self.target_transform = target_transform
        self.opts = opts
        self.use_optimized_latent = latent_path is not None
        
        # Initialize latent loading
        if latent_path is not None:
            self.latent_path = latent_path
            self.file_basenames = [data_utils.get_file_basename(path) for path in self.source_paths]
            
            if os.path.isfile(latent_path):
                # Load from single file (old behavior)
                self.latent_dict = torch.load(latent_path)
                self.latent_from_folder = False
                print(f"Loaded optimized latents from file: {latent_path}")
                print(f"Found {len(self.latent_dict)} latent codes")
            elif os.path.isdir(latent_path):
                # New behavior: Load from folder when needed
                self.latent_from_folder = True
                print(f"Using latent folder: {latent_path}")
                # Count how many latent files are available
                latent_files = [f for f in os.listdir(latent_path) if f.endswith('.pt')]
                print(f"Found {len(latent_files)} latent files in directory")
            else:
                self.use_optimized_latent = False
                print(f"Warning: Latent path {latent_path} is not valid, not using optimized latents")
        
    def __len__(self):
        return len(self.source_paths)

    def __getitem__(self, index):
        from_path = self.source_paths[index]
        from_im = Image.open(from_path)
        from_im = from_im.convert('RGB') if self.opts.label_nc == 0 else from_im.convert('L')

        to_path = self.target_paths[index]
        to_im = Image.open(to_path).convert('RGB')
        if self.target_transform:
            to_im = self.target_transform(to_im)

        if self.source_transform:
            from_im = self.source_transform(from_im)
        else:
            from_im = to_im
            
        # Return the image and the optimized latent if available
        if self.use_optimized_latent:
            basename = self.file_basenames[index]
            
            if self.latent_from_folder:
                # Load from individual file in folder
                latent_file = os.path.join(self.latent_path, f"{basename}.pt")
                if os.path.exists(latent_file):
                    try:
                        latent_data = torch.load(latent_file)
                        if isinstance(latent_data, dict) and 'latent' in latent_data:
                            latent = latent_data['latent']
                        else:
                            # Handle case where file contains the latent tensor directly
                            latent = latent_data
                        return from_im, to_im, latent
                    except Exception as e:
                        print(f"Error loading latent for {basename}: {e}")
            else:
                # Load from dictionary
                if basename in self.latent_dict:
                    if isinstance(self.latent_dict[basename], dict) and 'latent' in self.latent_dict[basename]:
                        latent = self.latent_dict[basename]['latent']
                    else:
                        # Handle case where dict contains the latent tensor directly
                        latent = self.latent_dict[basename]
                    return from_im, to_im, latent
                
        # If no latent is available or there was an error, return without latent
        return from_im, to_im