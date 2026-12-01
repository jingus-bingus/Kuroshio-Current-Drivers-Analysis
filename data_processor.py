import numpy as np
import xarray as xr

class Data_Processor:
    def __init__(self, dataset, pi_dataset=None,
                 lat_range=(0, 60), lon_range=(115, 250),        # input domain (wide)
                 score_lat=(10, 50), score_lon=(115, 200),       # where loss/metrics are computed
                 time_split=None, pi_split=None, inputs=None, targets=None, lags=(0, 6, 12)):
        def crop(d):
            if lat_range is not None: d = d.sel(lat=slice(*lat_range))
            if lon_range is not None: d = d.sel(lon=slice(*lon_range))
            return d

        self.runs = {"plio": crop(dataset)}
        if pi_dataset is not None:
            self.runs["pi"] = crop(pi_dataset)
            for c in ("lat", "lon"):
                assert np.allclose(self.runs["plio"][c], self.runs["pi"][c]), f"{c} differs between runs"

        self.dataset = self.runs["plio"]
        self.years = self.dataset.time.dt.year.values
        self.lags = list(lags)
        self.score_lat, self.score_lon = score_lat, score_lon

        self.time_split = time_split or {"train": (1178, 1195), "val": (1198, 1201), "test": (1204, 1207)}
        if "pi" in self.runs:
            y = self.runs["pi"].time.dt.year.values
            self.pi_split = pi_split or {"train": (int(y.min()), int(y.max()))}

        self.inputs = inputs or ["true_taux", "true_tauy", "wind_stress_curl", "TEMP"]
        self.targets = targets or ["true_zonal_velocity", "true_merid_velocity"]

        # ocean in every run (full input domain)
        m = np.ones(self.dataset["TEMP"].isel(time=0).shape, bool)
        for d in self.runs.values():
            m &= d["TEMP"].isel(time=0).notnull().values
        self.ocean = m                                            # NEW: full-domain ocean

        # NEW: scoring box
        lat = self.dataset.lat.values[:, None]
        lon = self.dataset.lon.values[None, :]
        box = np.ones_like(m)
        if score_lat is not None: box &= (lat >= score_lat[0]) & (lat <= score_lat[1])
        if score_lon is not None: box &= (lon >= score_lon[0]) & (lon <= score_lon[1])
        self.score_box = box
        self.mask = m & box                                       # loss / metrics / flattened targets
        assert self.mask.sum() > 0, "score box contains no ocean cells"

        self.H, self.W = m.shape
        self.channel_names = None
        self._cache = None
        print(f"grid {self.H}x{self.W}, ocean cells {m.sum()}, scored cells {self.mask.sum()}")

    # ---- helpers ----
    @staticmethod
    def _between(ds, lo, hi):
        """Select by integer year bounds (safe for cftime and years < 1000)."""
        yr = ds.time.dt.year.values
        return ds.isel(time=np.where((yr >= int(lo)) & (yr <= int(hi)))[0])

    def _train_range(self, run):
        return self.time_split["train"] if run == "plio" else self.pi_split["train"]

    # ---- normalization ----
    # calculates climatology for both preindustrial and pliocene separately
    # and calculates anomaly based on run clim
    def normalize(self):
        anoms, train_anoms = {}, []
        # steps through both runs 
        for run, ds in self.runs.items():
            # climatology calculated on train set only
            train = self._between(ds, *self._train_range(run))
            clim = train.groupby("time.month").mean("time")          # per-run climatology
            # anomaly = monthly mean - climatology
            anoms[run] = ds.groupby("time.month") - clim
            train_anoms.append(self._between(anoms[run], *self._train_range(run)))

        pooled = xr.concat(train_anoms, dim="time")
        sub = pooled
        if self.score_lat is not None: sub = sub.sel(lat=slice(*self.score_lat))
        if self.score_lon is not None: sub = sub.sel(lon=slice(*self.score_lon))
        sd = sub.std()                                            # was: pooled.std()
        self.sd = sd

        # preserve the wind's direction
        wind_sd = float(np.sqrt(sd["true_taux"]**2 + sd["true_tauy"]**2))

        self.norm_runs = {}
        for run, anom in anoms.items():
            norm = anom / sd
            norm["true_taux"] = anom["true_taux"] / wind_sd
            norm["true_tauy"] = anom["true_tauy"] / wind_sd
            self.norm_runs[run] = norm
        self.norm = self.norm_runs["plio"]
        return self.norm_runs

    # ---- arrays ----
    # creates and returns numpy arrays of all inputs X and zonal/meridional velocity Y
    def get_XY(self):
        if self._cache is None:
            self.normalize()
            m = self.ocean.astype(np.float32)                     # was: self.mask
            out = {}
            for run, norm in self.norm_runs.items():
                norm = norm.fillna(0)
                X = np.stack([norm[v].values for v in self.inputs], axis=1).astype(np.float32) * m
                Y = np.stack([norm[v].values for v in self.targets], axis=1).astype(np.float32) * m
                out[run] = (X, Y, norm.time.dt.year.values)
                print(f"{run}: X {X.shape}  Y {Y.shape}")
            self._cache = out
        return self._cache

    # in _lagged: per-variable lag lists instead of "TEMP -> [0]"
    def _lagged(self, X, Y, years, lags_by_var):
        t = np.arange(max(max(l) for l in lags_by_var.values()), X.shape[0])
        chans, names = [], []
        for i, var in enumerate(self.inputs):
            for lag in lags_by_var[var]:
                chans.append(X[t - lag, i]); names.append(f"{var}_lag{lag}")
        return np.stack(chans, axis=1), Y[t], years[t], names

    # creates X and Y train/test/val splits
    def split(self, lag=False, lags=None):
        lags = self.lags if lags is None else lags
        if isinstance(lags, dict):
            missing = [v for v in self.inputs if v not in lags]
            assert not missing, f"lags_by_var is missing inputs: {missing}"
            lags = {v: list(l) for v, l in lags.items()}
        else:
            # old behaviour: one list for the wind, TEMP at lag 0 only
            lags = {v: ([0] if v == "TEMP" else list(lags)) for v in self.inputs}
        
        parts = {"train": [], "val": [], "test": []}
        labels = []

        # loop twice if both preindustrial and pliocene are included
        for run, (X, Y, yrs) in self.get_XY().items():
            # add lagged channels
            if lag:
                X, Y, yrs, self.channel_names = self._lagged(X, Y, yrs, lags)
            sel = lambda lo, hi: (yrs >= int(lo)) & (yrs <= int(hi))
            rng = self._train_range(run)
            parts["train"].append((X[sel(*rng)], Y[sel(*rng)]))
            labels += [run] * int(sel(*rng).sum())
            
            # val/test are Pliocene only
            if run == "plio":
                for n in ("val", "test"):
                    s = sel(*self.time_split[n])
                    parts[n].append((X[s], Y[s]))

        self.train_run = np.array(labels)                  # "plio"/"pi" label per training sample
        out = {n: (np.concatenate([a for a, _ in p]), np.concatenate([b for _, b in p]))
               for n, p in parts.items()}
        print({n: v[0].shape[0] for n, v in out.items()}, "train by run:",
              {r: int((self.train_run == r).sum()) for r in self.runs})
        return out

    def split_flatten(self, lag=False, lags=None):
        s = self.split(lag, lags)
        fx = lambda a: a.reshape(len(a), -1)
        fy = lambda a: a[:, :, self.mask].reshape(len(a), -1)
        o = {n: (fx(x), fy(y)) for n, (x, y) in s.items()}
        return (o["train"][0], o["val"][0], o["test"][0],
                o["train"][1], o["val"][1], o["test"][1])

    def scale(self):
        return np.array([float(self.sd[t]) for t in self.targets])[None, :, None, None]

    # change flat outputs from Ridge to 2D array for mapping
    def unflatten(self, Yf):
        N = len(Yf)
        out = np.zeros((N, len(self.targets), self.H, self.W), dtype=np.float32)
        out[:, :, self.mask] = Yf.reshape(N, len(self.targets), self.mask.sum())
        return out