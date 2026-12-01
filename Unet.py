import numpy as np, torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import math

# encoder block extracts features from input
def block(i, o, p=0.1):
    # 2 convolutional layers
    # GroupNorm normalizes the activations
    # GELU provides non-linearity similar to ReLU only smooth at bend
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU(),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU(),
        nn.Dropout2d(p))    # randomly zeroes feature channels to prevent overfitting

# UNet architecture
# very small UNet for use with small amount of samples
class UNet(nn.Module):
    def __init__(self, in_ch, out_ch=2, f=16):
        super().__init__()
        # encoder
        self.e1, self.e2, self.e3 = block(in_ch, f), block(f, 2*f), block(2*f, 4*f)
        # bottleneck
        self.bott = block(4*f, 8*f)
        self.pool = nn.MaxPool2d(2)
        # decoder
        self.u3 = nn.ConvTranspose2d(8*f, 4*f, 2, stride=2); self.d3 = block(8*f, 4*f)
        self.u2 = nn.ConvTranspose2d(4*f, 2*f, 2, stride=2); self.d2 = block(4*f, 2*f)
        self.u1 = nn.ConvTranspose2d(2*f, f, 2, stride=2);   self.d1 = block(2*f, f)
        self.out = nn.Conv2d(f, out_ch, 1)

    def forward(self, x):
        # encoder
        # each level halves resolution with maxpool
        # size decreases and features increase
        e1 = self.e1(x) 
        e2 = self.e2(self.pool(e1)) 
        e3 = self.e3(self.pool(e2))
        # bottleneck reduces input to be very small with main features
        b = self.bott(self.pool(e3))
        # decoder
        # reconstructs input size through upsampling
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)

# Training the UNet
class Unet_Train:
    def __init__(self, prep, lag=False, lags=None, channels=None,
                 batch_size=16, pool_levels=3):
        """
        prep:     a Data_Processor (already cropped)
        lag:      use the lagged dataset
        channels: optional list of channel indices for ablations (e.g. [3] = TEMP only)
        """
        self.prep = prep
        self.H, self.W = prep.H, prep.W # save dimensions of dataset
        # use gpu if available
        self.device = ("cuda" if torch.cuda.is_available()
                       else "mps" if torch.backends.mps.is_available() else "cpu")

        # padded size must be divisible by 2**pool_levels
        mult = 2 ** pool_levels
        self.PH, self.PW = self.pad_size(self.H, mult), self.pad_size(self.W, mult)

        self.lag = lag
        # split comes from the processor, so it uses the same crop, years and buffers
        s = prep.split(lag=lag, lags=lags)
        if channels is not None:
            s = {k: (x[:, channels], y) for k, (x, y) in s.items()}

        # create tensors of dataset samples
        self.Xtr_t, self.Ytr_t = map(self.to_t, s["train"])
        self.Xva_t, self.Yva_t = map(self.to_t, s["val"])
        self.Xte_t, self.Yte_t = map(self.to_t, s["test"])

        # mask from the cropped data
        mask = prep.mask.astype(np.float32)
        self.mask_p = self.pad_to(mask)                                   # numpy (PH, PW)
        self.mask_t = torch.from_numpy(self.mask_p)[None, None].to(self.device)

        self.in_ch = self.Xtr_t.shape[1]

        # dataloader object to pass to UNet
        self.train_dl = DataLoader(TensorDataset(self.Xtr_t, self.Ytr_t),
                                   batch_size=batch_size, shuffle=True)
        print(f"grid {self.H}x{self.W} -> padded {self.PH}x{self.PW}, in_ch={self.in_ch}, "
              f"train/val/test = {len(self.Xtr_t)}/{len(self.Xva_t)}/{len(self.Xte_t)}")

    # padding for different sizes of crops
    @staticmethod
    def pad_size(n, mult=8): return math.ceil(n / mult) * mult

    # zero pads the dataset on bottom and right edges
    # pads to a multiple of 2^(# of pooling layers)
    def pad_to(self, a):
        ph, pw = self.PH - a.shape[-2], self.PW - a.shape[-1]
        return np.pad(a, [(0, 0)] * (a.ndim - 2) + [(0, ph), (0, pw)])

    # tensor from numpy array
    def to_t(self, a):
        return torch.from_numpy(self.pad_to(a).astype(np.float32))

    # computes mean squared error for the training loop
    def masked_mse(self, pred, y, m):
        return (((pred - y) ** 2) * m).sum() / (m.sum() * pred.shape[0] * pred.shape[1])

    # runs inference with model given X
    @torch.no_grad()
    def predict(self, model, X, bs=32):
        model.eval()
        return torch.cat([model(X[i:i+bs].to(self.device)).cpu() for i in range(0, len(X), bs)])

    # calculates variance-weighted R2 values over ocean pixels
    def r2_vw(self, pred, Y):
        m = self.mask_p.astype(bool)
        p, y = pred.numpy()[:, :, m], Y.numpy()[:, :, m]
        p, y = p.reshape(len(p), -1), y.reshape(len(y), -1)
        return 1 - ((y - p) ** 2).sum() / ((y - y.mean(0)) ** 2).sum()

    # trains the UNet
    def fit(self, epochs=200, lr=1e-3, wd=1e-2, patience=50, noise=0.05, seed=0, f=16):
        # set seed for starting weights of UNet
        torch.manual_seed(seed)
        # init model as UNet on selected device
        model = UNet(self.in_ch, f=f).to(self.device)
        # initialize optimizer for training loop
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        # set a scheduler to adjust learning rate through training
        # learning rate higher at begin for immediate large improvements
        # lr lower later in training 
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=8)
        best, best_state, wait = -np.inf, None, 0
        self.history = {"train_loss": [], "val_r2": []}

        # train model over epoch amount with early stopping
        for ep in range(epochs):
            model.train()
            # loops through batches 
            for xb, yb in self.train_dl:
                # batch to device e.g. gpu 
                xb, yb = xb.to(self.device), yb.to(self.device)
                # introduce noise to discourage memorization
                # helpful for small dataset
                xb = xb + noise * torch.randn_like(xb)
                # calculate loss
                loss = self.masked_mse(model(xb), yb, self.mask_t)
                # clears prev gradient, backpropogration to compute new gradient
                # then updates weights with gradient
                opt.zero_grad(); loss.backward(); opt.step()
            # calculate R2 score on val set
            val_r2 = self.r2_vw(self.predict(model, self.Xva_t), self.Yva_t)
            # save metrics
            self.history["train_loss"].append(loss.item())
            self.history["val_r2"].append(val_r2)
            sched.step(val_r2)  # update scheduler
            if val_r2 > best:
                self.best_epoch = ep
                best, wait = val_r2, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                # break loop if num epochs since last val_R2 improvement >= patience
                wait += 1
                if wait >= patience: break
            # print matrix every 10 epochs
            if ep % 10 == 0:
                print(f"ep {ep:3d}  train loss {loss.item():.3f}  val R² {val_r2:.3f}")
        model.load_state_dict(best_state)      # restore the best epoch (see note below)
        self.model, self.best_val = model, best
        return model, best

    # print R2 score for each set
    def print_metrics(self):
        print("train R²:", self.r2_vw(self.predict(self.model, self.Xtr_t), self.Ytr_t))
        print("val R²:  ", self.best_val)
        print("test R²: ", self.r2_vw(self.predict(self.model, self.Xte_t), self.Yte_t))

    # outputs prediction and truth for mapping errors
    def maps(self, split="test"):
        """Predictions and truth as (N, 2, H, W) in physical units (cm/s), padding removed."""
        X, Y = {"train": (self.Xtr_t, self.Ytr_t), "val": (self.Xva_t, self.Yva_t),
                "test": (self.Xte_t, self.Yte_t)}[split]
        sc = self.prep.scale()
        pred = self.predict(self.model, X).numpy()[..., :self.H, :self.W] * sc
        true = Y.numpy()[..., :self.H, :self.W] * sc
        return pred, true