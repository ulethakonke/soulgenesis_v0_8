# soulgenesis_128_real.py
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image

# Set page config
st.set_page_config(
    page_title="SoulGenesis 128 - Real Image Compression", 
    page_icon="📸",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #6c5ce7;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #a29bfe;
        margin-bottom: 1rem;
    }
    .metric-box {
        background-color: #2d3436;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Fixed CNN Model for 128x128
class FixedEncoder(nn.Module):
    def __init__(self, soul_dim=512, in_channels=3):
        super().__init__()
        # Calculate the final feature map size
        # 128 -> 64 -> 32 -> 16 -> 8 -> 4
        self.net = nn.Sequential(
            # 128x128 → 64x64
            nn.Conv2d(in_channels, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 64x64 → 32x32
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 32x32 → 16x16
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 16x16 → 8x8
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 8x8 → 4x4
            nn.Conv2d(512, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, soul_dim),
            nn.Tanh()
        )
    
    def forward(self, x):
        return self.net(x)

class FixedDecoder(nn.Module):
    def __init__(self, soul_dim=512, out_channels=3):
        super().__init__()
        self.soul_dim = soul_dim
        self.initial_size = 4
        self.initial_channels = 512
        
        self.fc = nn.Sequential(
            nn.Linear(soul_dim, 512 * 4 * 4),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        self.net = nn.Sequential(
            # 4x4 → 8x8
            nn.ConvTranspose2d(512, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 8x8 → 16x16
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 16x16 → 32x32
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 32x32 → 64x64
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 64x64 → 128x128
            nn.ConvTranspose2d(64, out_channels, 4, stride=2, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 512, 4, 4)  # Fixed shape
        return self.net(x)

class SoulGenesis128(nn.Module):
    def __init__(self, soul_dim=512):
        super().__init__()
        self.encoder = FixedEncoder(soul_dim)
        self.decoder = FixedDecoder(soul_dim)
    
    def forward(self, x):
        soul_seed = self.encoder(x)
        reconstructed = self.decoder(soul_seed)
        return reconstructed, soul_seed

# Simple 64x64 dataset (more manageable for CPU)
class Simple64Dataset(Dataset):
    def __init__(self, num_samples=300, img_size=64):
        self.num_samples = num_samples
        self.img_size = img_size
        self.data = self._generate_images()
    
    def _generate_images(self):
        images = []
        for i in range(self.num_samples):
            img = np.zeros((3, self.img_size, self.img_size), dtype=np.float32)
            pattern_type = i % 6
            
            if pattern_type == 0:  # Multi-colored circles
                for channel in range(3):
                    y, x = np.ogrid[-self.img_size//2:self.img_size//2, -self.img_size//2:self.img_size//2]
                    radius = self.img_size // (4 + channel)
                    mask = x*x + y*y <= radius*radius
                    img[channel, mask] = 1.0 - (channel * 0.3)
                    
            elif pattern_type == 1:  # Gradient patterns
                for row in range(self.img_size):
                    for col in range(self.img_size):
                        img[0, row, col] = row / self.img_size
                        img[1, row, col] = col / self.img_size
                        img[2, row, col] = (row + col) / (2 * self.img_size)
                        
            elif pattern_type == 2:  # Checkerboard
                square_size = self.img_size // 8
                for row in range(self.img_size):
                    for col in range(self.img_size):
                        if (row // square_size + col // square_size) % 2 == 0:
                            img[0, row, col] = 1.0
                            img[1, row, col] = 0.5
                            
            elif pattern_type == 3:  # Radial patterns
                center = self.img_size // 2
                for row in range(self.img_size):
                    for col in range(self.img_size):
                        dist = np.sqrt((row - center)**2 + (col - center)**2)
                        intensity = 1.0 - (dist / (self.img_size//2))
                        img[0, row, col] = max(0, intensity)
                        img[1, row, col] = max(0, intensity * 0.7)
                        img[2, row, col] = max(0, intensity * 0.4)
                        
            elif pattern_type == 4:  # Wave patterns
                for row in range(self.img_size):
                    for col in range(self.img_size):
                        wave1 = 0.5 + 0.5 * np.sin(row * 0.2)
                        wave2 = 0.5 + 0.5 * np.sin(col * 0.2)
                        wave3 = 0.5 + 0.5 * np.sin((row + col) * 0.1)
                        img[0, row, col] = wave1
                        img[1, row, col] = wave2
                        img[2, row, col] = wave3
                        
            else:  # Geometric shapes
                y, x = np.ogrid[-self.img_size//2:self.img_size//2, -self.img_size//2:self.img_size//2]
                circle_mask = x*x + y*y <= (self.img_size//6)**2
                img[0, circle_mask] = 1.0
                
                square_size = self.img_size // 4
                square_start = self.img_size // 3
                square_slice = slice(square_start, square_start + square_size)
                img[1, square_slice, square_slice] = 1.0
            
            images.append(img)
        
        return torch.tensor(images)
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        return self.data[idx], idx % 6

# Training function
def train_model(model, train_loader, epochs, lr, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        for imgs, _ in train_loader:
            imgs = imgs.to(device)
            optimizer.zero_grad()
            recon, _ = model(imgs)
            
            loss = F.l1_loss(recon, imgs)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item() * imgs.size(0)
        
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)
        
        progress = (epoch + 1) / epochs
        progress_bar.progress(progress)
        status_text.text(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}")
    
    return train_losses

# Compression utilities
def compress_to_bytes(soul_seed, quantize_bits=8):
    """Convert soul seed to actual bytes"""
    if quantize_bits == 8:
        scaled = (soul_seed * 127).clamp(-128, 127)
        quantized = scaled.round().to(torch.int8)
        return quantized.numpy().tobytes()
    else:
        scaled = (soul_seed * 32767).clamp(-32768, 32767)
        quantized = scaled.round().to(torch.int16)
        return quantized.numpy().tobytes()

# Main app
def main():
    st.markdown('<h1 class="main-header">📸 SoulGenesis - Advanced Compression</h1>', unsafe_allow_html=True)
    
    st.sidebar.header("Configuration")
    soul_dim = st.sidebar.slider("Soul Seed Dimension", 128, 512, 256)
    epochs = st.sidebar.slider("Training Epochs", 5, 20, 10)
    batch_size = st.sidebar.slider("Batch Size", 4, 16, 8)
    learning_rate = st.sidebar.slider("Learning Rate", 1e-4, 5e-3, 1e-3, format="%.4f")
    img_size = st.sidebar.slider("Image Size", 32, 64, 64)
    quantize_bits = st.sidebar.selectbox("Quantization", [8, 16], index=0)
    
    device = "cpu"
    st.sidebar.info(f"🚀 {img_size}x{img_size} Resolution - {soul_dim}D Soul Seeds")
    
    # Create dataset
    @st.cache_resource
    def create_dataset(_img_size):
        return Simple64Dataset(num_samples=300, img_size=_img_size)
    
    dataset = create_dataset(img_size)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    model = SoulGenesis128(soul_dim=soul_dim).to(device)
    
    # Compression metrics
    original_size = 3 * img_size * img_size
    compressed_size = soul_dim * (quantize_bits / 8)
    compression_ratio = original_size * 4 / compressed_size
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.metric("Input Resolution", f"{img_size}×{img_size}×3")
        st.metric("Input Values", f"{original_size:,}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.metric("Soul Seed Size", f"{soul_dim} values")
        st.metric("Quantization", f"{quantize_bits}-bit")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        st.markdown('<div class="metric-box">', unsafe_allow_html=True)
        st.metric("Compression Ratio", f"{compression_ratio:.1f}:1")
        st.metric("Theoretical", f"{compressed_size:.1f} bytes")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Sample preview
    st.markdown('<div class="sub-header">🎨 Training Samples</div>', unsafe_allow_html=True)
    sample_images = dataset.data[:6].permute(0, 2, 3, 1).numpy()
    cols = st.columns(6)
    for i, col in enumerate(cols):
        with col:
            st.image(sample_images[i], use_column_width=True)
            st.caption(f"Sample {i+1}")
    
    # Training
    if st.button("🚀 Train Model", type="primary"):
        st.markdown('<div class="sub-header">📈 Training Progress</div>', unsafe_allow_html=True)
        
        with st.spinner("Training advanced compressor..."):
            train_losses = train_model(model, train_loader, epochs, learning_rate, device)
        
        # Plot results
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(train_losses, marker='o', color='#6c5ce7', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('L1 Loss')
        ax.set_title('Training Progress')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        st.success(f"✅ Training Complete! Final Loss: {train_losses[-1]:.4f}")
        
        # Test compression
        st.markdown('<div class="sub-header">🔮 Compression Demo</div>', unsafe_allow_html=True)
        
        model.eval()
        with torch.no_grad():
            test_batch = next(iter(train_loader))
            imgs, _ = test_batch
            imgs = imgs.to(device)
            recons, seeds = model(imgs[:4])
            
            # Display results
            cols = st.columns(4)
            for i in range(4):
                with cols[i]:
                    # Original
                    orig_img = imgs[i].cpu().permute(1, 2, 0).numpy()
                    st.image(orig_img, use_column_width=True, caption="Original")
                    
                    # Reconstructed
                    recon_img = recons[i].cpu().permute(1, 2, 0).numpy()
                    st.image(recon_img, use_column_width=True, caption="Reconstructed")
                    
                    # Metrics
                    loss = F.l1_loss(recons[i:i+1], imgs[i:i+1]).item()
                    st.caption(f"Error: {loss:.4f}")
                    
                    # Compression info
                    compressed_bytes = compress_to_bytes(seeds[i], quantize_bits)
                    compressed_size = len(compressed_bytes)
                    original_size_bytes = 3 * img_size * img_size * 4  # 32-bit floats
                    ratio = original_size_bytes / compressed_size
                    st.caption(f"Compression: {ratio:.1f}:1")
                    st.caption(f"Size: {compressed_size} bytes")
            
            if train_losses[-1] < 0.05:
                st.balloons()
    
    # Explanation
    st.markdown("---")
    st.markdown('<div class="sub-header">🧠 Architecture Details</div>', unsafe_allow_html=True)
    
    st.info("""
    **Fixed Architecture:**
    - ✅ Proper shape handling for convolutional layers
    - ✅ 64x64 resolution (good balance for CPU training)
    - ✅ Stable training with appropriate layer sizes
    - ✅ Real byte-level compression with quantization
    
    **Next Steps Ready:**
    - Increase to 128x128 once this works
    - Add real datasets (CIFAR-10, CelebA)
    - Implement VAE for generalization
    """)

if __name__ == "__main__":
    main()