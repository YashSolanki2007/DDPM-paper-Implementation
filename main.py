'''
Notes from the paper 
paper uses learned variance but will make use of constant variance only here 
because as per them in simple cases the constant variance works just as well 


forward diffusion process 
variance distribution (beta) dependent on time step between (0, 1)
alpha_t = 1 - beta_t and 
alpha_bar_t = cumulative product of alpha_t from 1 to t 


reverse diffusion process 

model architecture 

hyperparameters
T = 1000 as per DDPM paper (maybe make use of torch arange for this)
beta has a linear scalling from 10^-4 to 0.02 across the T time steps maybe make use of 
the torch linspace function for the generation



output shape of the forward diffusion = input shape of the images 
maybe also implement EMA 


model architecture 
U-Net 
head_size in self attention = d_model // num_heads

'''
import torch 
from torch import nn 
import pandas as pd 
import matplotlib.pyplot as plt  
import math 
from torch.utils.data import DataLoader, TensorDataset


data = pd.read_csv("mnist_train_small.csv")
labels = data['6']
train_size = 5000
images = data.drop('6', axis=1).values[:train_size]
images = torch.tensor(images, dtype=torch.float32)
images = (images / 127.5) - 1.0
images = images.view(-1, 1, 28, 28)  
assert images.shape == (train_size, 1, 28, 28)


T = 1000 
time = torch.arange(1, T + 1)
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1 - betas 
alpha_hat = torch.cumprod(alphas, dim=0)  


def forward_diffusion(x_0, t):
    noise = torch.randn_like(x_0)
    sqrt_alpha_hat = torch.sqrt(alpha_hat[t - 1]).view(-1, 1, 1, 1)
    sqrt_one_minus_alpha_hat = torch.sqrt(1 - alpha_hat[t - 1]).view(-1, 1, 1, 1)
    x_t = sqrt_alpha_hat * x_0 + sqrt_one_minus_alpha_hat * noise
    assert x_t.shape == x_0.shape 
    return x_t, noise

class PositionalEmbedding(nn.Module):
    '''
    here sequence length is the number of time steps which = T = 1000
    '''
    def __init__(self, sequence_length, embed_dim):
        super().__init__()
        self.sequence_length = sequence_length
        self.embed_dim = embed_dim
        position_embed = torch.zeros(self.sequence_length, self.embed_dim)

        for pos in range(len(position_embed)):
            for i in range(len(position_embed[pos])):
                div_term = 10000 ** (2 * i / self.embed_dim)
                if i % 2 == 0:
                    position_embed[pos][i] = math.sin(pos / div_term)
                else:
                    position_embed[pos][i] = math.cos(pos / div_term)

        self.register_buffer('position_embed', position_embed)

    def forward(self, token_embed):
        return token_embed + self.position_embed


class TimeEmbedding(nn.Module):
    def __init__(self, sequence_length=1000, embed_dim=128, out_dim=64):
        super().__init__()
        self.pos = PositionalEmbedding(sequence_length, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, out_dim)
        )

    def forward(self, t):
        t_embed = self.pos.position_embed[t]
        return self.mlp(t_embed)
    


class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.step = 0

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def step_ema(self, ema_model, model, step_start_ema=2000):
        if self.step < step_start_ema:
            self.reset_parameters(ema_model, model)
            self.step += 1
            return
        self.update_model_average(ema_model, model)
        self.step += 1

    def reset_parameters(self, ema_model, model):
        ema_model.load_state_dict(model.state_dict())


'''
Information about the UNet paper 
following the exact architechture from 
https://pytorch.org/hub/mateuszbuda_brain-segmentation-pytorch_unet/

not making use of attention at the moment 
can convert the 28 x 28 images into 7 x 7 by using 2 downsampling layers in this case 
and then checking if additional are needed for better accuracy

input shape should equal output shape 

downsampling shapes (excluding positional embeddings)
(1, 28, 28) -> (32, 14, 14) -> (64, 7, 7)
upsampling shapes
(64, 7, 7) -> (32, 14, 14) -> (1, 28, 28)

'''
class DownBlock(nn.Module): 
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.c1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.r1 = nn.ReLU()
        self.c2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.r2 = nn.ReLU()
        self.m = nn.MaxPool2d(kernel_size=2, stride=2)
        self.time_proj = nn.Linear(time_dim, out_channels)
    
    def forward(self, x, t_embed):
        x = self.c1(x)
        x = self.r1(x)

        t = self.time_proj(t_embed).unsqueeze(-1).unsqueeze(-1)
        x = x + t

        x = self.c2(x)
        x = self.r2(x)
        skip = x
        x = self.m(x)
        return x, skip


class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.ct = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
    
    def forward(self, x):
        return self.ct(x)


class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels, time_dim): 
        super().__init__()
        self.up = UpConv(in_channels, out_channels)
        self.c1 = nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.r1 = nn.ReLU()
        self.c2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.r2 = nn.ReLU()
        self.time_proj = nn.Linear(time_dim, out_channels)

    def forward(self, x, skip, t_embed):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)

        x = self.c1(x)
        x = self.r1(x)

        t = self.time_proj(t_embed).unsqueeze(-1).unsqueeze(-1)
        x = x + t

        x = self.c2(x)
        x = self.r2(x)
        return x


class UNet(nn.Module): 
    def __init__(self): 
        super().__init__()
        self.time_embed = TimeEmbedding(sequence_length=1000, embed_dim=128, out_dim=64)

        self.down1 = DownBlock(1, 32, time_dim=64)
        self.down2 = DownBlock(32, 64, time_dim=64)

        self.up1 = UpBlock(64, 32, 64, time_dim=64)
        self.up2 = UpBlock(32, 1, 32, time_dim=64)

    def forward(self, x, t):
        t_embed = self.time_embed(t)

        x, skip1 = self.down1(x, t_embed)
        x, skip2 = self.down2(x, t_embed)

        x = self.up1(x, skip2, t_embed)
        x = self.up2(x, skip1, t_embed)
        return x


epochs = 15
unet = UNet()
ema_unet = UNet()
ema = EMA(beta=0.995)
optimizer = torch.optim.NAdam(unet.parameters(), lr=3e-3)
loss_fn = nn.MSELoss()

dataset = TensorDataset(images)
batch_size = 5
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

print("Begining training")
for epoch in range(epochs):
    total_loss = 0
    for batch in dataloader:
        x_0 = batch[0]
        batch_size = x_0.size(0)

        t = torch.randint(0, T, (batch_size,))  
        x_t, noise = forward_diffusion(x_0, t)
        optimizer.zero_grad()
        pred_noise = unet(x_t, t) 
        loss = loss_fn(pred_noise, noise)
        loss.backward()
        optimizer.step()
        ema.step_ema(ema_unet, unet)

        total_loss += loss.item() * batch_size

    avg_loss = total_loss / len(dataset)
    print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.6f}")
print("Training done")


unet.eval()  
num_samples = 16  
T = 1000

betas = torch.linspace(1e-4, 0.02, T)
alphas = 1 - betas
alpha_hat = torch.cumprod(alphas, dim=0)
sqrt_recip_alpha = torch.sqrt(1 / alphas)
sqrt_one_minus_alpha_hat = torch.sqrt(1 - alpha_hat)

x_t = torch.randn(num_samples, 1, 28, 28)

for t_inv in reversed(range(1, T + 1)):
    t = torch.tensor([t_inv - 1] * num_samples)
    
    with torch.no_grad():
        pred_noise = unet(x_t, t)
    
    coef1 = 1 / torch.sqrt(alphas[t_inv - 1])
    coef2 = betas[t_inv - 1] / torch.sqrt(1 - alpha_hat[t_inv - 1])
    x_0_pred = (x_t - coef2 * pred_noise) * coef1

    if t_inv > 1:
        noise = torch.randn_like(x_t)
        sigma = torch.sqrt(betas[t_inv - 1])
        x_t = x_0_pred + sigma * noise
    else:
        x_t = x_0_pred

generated_images = x_t.detach()

fig, axes = plt.subplots(4, 4, figsize=(6,6))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(generated_images[i,0], cmap='gray')
    ax.axis('off')
plt.show()
