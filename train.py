import torch
import torch.optim as optim
from model import FlowMatchingModel
from data_prep import get_dataloader
import matplotlib.pyplot as plt

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    spectral_dim = 100
    cond_dim = 3
    model = FlowMatchingModel(spectral_dim, cond_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    dataloader = get_dataloader()

    num_epochs = 50
    losses = []

    for epoch in range(num_epochs):
        epoch_loss = 0
        for spectra, params in dataloader:
            spectra, params = spectra.to(device), params.to(device)
            
            optimizer.zero_grad()
            loss = model.loss(spectra, params)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        losses.append(avg_loss)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.6f}")

    # Save model
    torch.save(model.state_dict(), "stellar_flow.pth")
    
    # Plot loss
    plt.figure()
    plt.plot(losses)
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.savefig("loss_curve.png")
    
    # Sample and visualize
    model.eval()
    test_params = torch.tensor([[0.8, 0.2, 0.5]], device=device) # High Teff, Low logg
    sample = model.sample(test_params).cpu().numpy()[0]
    
    plt.figure()
    plt.plot(sample)
    plt.title("Generated Stellar Spectrum")
    plt.savefig("sample_spectrum.png")
    print("Training complete. Saved model and plots.")

if __name__ == "__main__":
    train()
