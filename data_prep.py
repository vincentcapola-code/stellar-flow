import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

class StellarDataset(Dataset):
    def __init__(self, num_samples=5000, spectral_dim=100):
        # Synthetic data generation for demonstration
        # In a real scenario, this would load PHOENIX or Gaia data
        self.params = np.random.rand(num_samples, 3).astype(np.float32) # Teff, logg, [Fe/H]
        
        # Create synthetic spectra based on parameters (toy model)
        # Spectrum = base + param_effect + noise
        wavelengths = np.linspace(0, 1, spectral_dim)
        self.spectra = np.zeros((num_samples, spectral_dim), dtype=np.float32)
        
        for i in range(num_samples):
            teff, logg, feh = self.params[i]
            # Simple absorption lines influenced by parameters
            line1 = 1.0 - 0.5 * teff * np.exp(-((wavelengths - 0.3)**2) / 0.01)
            line2 = 1.0 - 0.3 * logg * np.exp(-((wavelengths - 0.7)**2) / 0.01)
            line3 = 1.0 - 0.4 * feh * np.exp(-((wavelengths - 0.5)**2) / 0.005)
            self.spectra[i] = line1 * line2 * line3 + np.random.normal(0, 0.01, spectral_dim)

    def __len__(self):
        return len(self.params)

    def __getitem__(self, idx):
        return torch.from_numpy(self.spectra[idx]), torch.from_numpy(self.params[idx])

def get_dataloader(batch_size=64):
    dataset = StellarDataset()
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
