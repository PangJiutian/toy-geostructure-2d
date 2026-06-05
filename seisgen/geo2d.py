"""
Created on Sun Sep 21 2025
@author: Qi Pang
Theme: 2d geological modeling

Inspired by the structural modeling workflow proposed in:
Wu et al., 2020, Building realistic structure models to train convolutional neural networks for seismic structural interpretation, Geophysics.
"""
import warnings
import numpy as np
from typing import Tuple
from scipy.ndimage import map_coordinates
from dataclasses import dataclass

from sklearn.linear_model import LinearRegression
from scipy.ndimage import gaussian_filter1d


@dataclass
class FoldParameters:
    angle: float
    angle_weight: float
    n_gaus: int
    sigma_range: Tuple[float, float]
    amp_range: Tuple[float, float]
    min_d: float


@dataclass
class FaultParameters:
    faults_num: int
    dip: Tuple[float, float]
    l_x: Tuple[float, float]
    max_displacement: Tuple[float, float]
    reverse_drag_r: Tuple[float, float]
    displacement_ratio: float


def sample_points(N, d, x_range):
    points = []
    while len(points) < N:
        x = np.random.uniform(*x_range)
        if all(abs(x - p) > d for p in points):
            points.append(x)
    return points


def sample_points_2d(region):
    x_min, x_max, y_min, y_max = region
    x = np.random.uniform(x_min, x_max)
    y = np.random.uniform(y_min, y_max)
    return x, y


def detect_ellipse(center1, center2, a1, a2):
    dist = np.linalg.norm(np.array(center1) - np.array(center2))
    return dist > (a1 + a2)


def generate_depth_stack(total_depth, mean_thickness_ratio=0.08, shallowest_thickness=20):
    depth_stack = []
    previous_depth = total_depth
    basic_thickness = mean_thickness_ratio * total_depth
    for _ in range(total_depth):
        thickness_factor = np.random.uniform(0.8, 1.2)
        mapped_thickness = thickness_factor * basic_thickness
        current_depth = previous_depth - mapped_thickness
        if current_depth <= shallowest_thickness:
            break
        depth_stack.append(current_depth)
        previous_depth = current_depth
    depth_stack = np.append(np.array(depth_stack[::-1]).astype(int), total_depth)
    return depth_stack


def estimate_slope(well):
    depth = np.arange(len(well)).reshape(-1, 1)
    model = LinearRegression().fit(depth, well)
    return model.coef_[0]


def remove_trend(well, sigma=3):
    return well - gaussian_filter1d(well, sigma=sigma)


def add_new_trend(well):
    slope = estimate_slope(well)
    well_trend = well.min() + slope * np.arange(well.shape[0])
    well_shift = well_trend + remove_trend(well)
    return well_shift


class ModelGenerator:
    def __init__(self, axis_max=[1.28e5, 1.28e5], axis_sample=[1e3, 1e3]):
        super().__init__()
        # calculate basic data
        self.x_max, self.z_max = axis_max[0], axis_max[1]
        self.dx, self.dz = axis_sample[0], axis_sample[1]

        self.x = np.arange(0, self.x_max, step=self.dx, dtype="float32")
        self.z = np.arange(0, self.z_max, step=self.dz, dtype="float32")

        self.x_grid, self.z_grid = np.meshgrid(self.x, self.z, indexing="ij")

        self.z_fold = np.copy(self.z_grid).astype("float32")
        self.x_fault = np.copy(self.x_grid).astype("float32")
        self.z_fault = np.copy(self.z_grid).astype("float32")

    def _ricker_wavelet(self, peak_freq, samples, dt):
        t = np.arange(samples) * (dt / 1000)
        t = np.concatenate((np.flipud(-t[1:]), t), axis=0)
        ricker = (1.0 - 2.0 * (np.pi**2) * (peak_freq**2) * (t**2)) * np.exp(
            -(np.pi**2) * (peak_freq**2) * (t**2)
        )
        return t, ricker

    def cal_seis(self, imp_data, peak_freq, samples, dt=1):
        logimp = np.log(imp_data)
        rr = np.zeros_like(imp_data)

        rr[1:-1, :] = 0.5 * (logimp[2:, :] - logimp[:-2, :])
        _, w = self._ricker_wavelet(peak_freq, samples, dt)

        seis = np.zeros_like(rr)
        for i in range(imp_data.shape[1]):
            seis[:, i] = np.convolve(rr[:, i], w, mode="same")
        return seis

    def _blockify_well(self, well, mean_thickness_ratio, trace_num=None, shallowest_thickness=20):
        if trace_num is None:
            trace_num = well.shape[0]
        well_new = add_new_trend(well)
        depth_stack = generate_depth_stack(well.shape[0], mean_thickness_ratio, shallowest_thickness)
        well_blocky = np.zeros_like(well_new)
        start = 0
        for end in depth_stack:
            well_blocky[start:end] = well_new[start:end].mean()
            start = end
        prop_layered = np.tile(well_blocky.reshape(-1, 1), (1, trace_num))
        return prop_layered

    def gen_fold_2d(
        self,
        data,
        fold_para: FoldParameters = None,
        linear=False,
        inter=True,
        method="linear",
        **kwargs
    ):
        # data -> [nxl/nim, nt]
        angle = fold_para.angle
        angle_weight = fold_para.angle_weight
        n_gaus = fold_para.n_gaus
        sigma_range = fold_para.sigma_range
        amp_range = fold_para.amp_range
        min_d = fold_para.min_d
        

        linear_angle = np.radians(angle)
        a = np.random.uniform(-np.tanh(linear_angle), np.tanh(linear_angle))
        c0 = -(a * (self.x_max - 1) // 2)
        linear_shift = a * self.x_grid + c0

        gauss_shift = 0
        x0_list = sample_points(n_gaus, min_d, [0, self.x_max])

        for mu_x in x0_list:
            sigma = np.random.uniform(sigma_range[0], sigma_range[1]) * self.x_max
            A = np.random.uniform(amp_range[0], amp_range[1]) * self.z_max
            shift = A * np.exp(-((self.x_grid - mu_x) ** 2) / (2 * sigma**2))
            gauss_shift += shift

        gauss_shift *= 1.3 * self.z_grid / self.z_max

        self.z_fold = np.copy(self.z_grid).astype("float32")
        if linear:
            self.z_fold -= gauss_shift + linear_shift * angle_weight
        else:
            self.z_fold -= gauss_shift

        self.z_fold = np.clip(self.z_fold, 0, self.z_max)

        if inter:
            coords = np.vstack([self.x_grid.ravel() / self.dx, self.z_fold.ravel() / self.dz])

            if data.ndim == 1:
                mean_thickness_ratio = kwargs.get("mean_thickness_ratio", 0.08)
                trace_num = kwargs.get("trace_num", None)
                data = self._blockify_well(data, mean_thickness_ratio, trace_num).T

            data_fold = map_coordinates(data, coords, order=1, mode="nearest")
            data_fold = data_fold.reshape(data.shape)
            return data_fold.T
        else:
            return data.T

    def _sample_fault_centers(self, n, reverse_r_list, max_tries=3000):
        """
        center sampling for multiple faults.
        """
        z_min, z_max = 0.30 * self.z_max, 0.70 * self.z_max
        x_edges = np.linspace(0.10 * self.x_max, 0.90 * self.x_max, n + 1)

        centers = []
        for i in range(n):
            x_min, x_max = x_edges[i], x_edges[i + 1]
            relax = 1.0
            placed = False

            for _stage in range(6):
                for _ in range(max_tries // 6):
                    x0 = np.random.uniform(x_min, x_max)
                    z0 = np.random.uniform(z_min, z_max)

                    if not centers:
                        centers.append([x0, z0])
                        placed = True
                        break

                    ok = True
                    for j, c in enumerate(centers):
                        dmin = relax * (reverse_r_list[i] + reverse_r_list[j])
                        if np.linalg.norm(np.array([x0, z0]) - np.array(c)) < dmin:
                            ok = False
                            break

                    if ok:
                        centers.append([x0, z0])
                        placed = True
                        break

                if placed:
                    break
                relax *= 0.85

            if not placed:
                warnings.warn(
                    f"Could not place fully non-overlapping center for fault #{i}. "
                    f"Using fallback placement."
                )
                x0 = np.random.uniform(x_min, x_max)
                z0 = np.random.uniform(z_min, z_max)
                centers.append([x0, z0])

        return centers

    def gen_fault_2d(self, data, fault_para: FaultParameters = None, folded=None, **kwargs):
        """Generate synthetic faults."""
        n = fault_para.faults_num
        dip_range = fault_para.dip
        l_x_range = fault_para.l_x
        d_max_range = fault_para.max_displacement
        reverse_r_range = fault_para.reverse_drag_r
        lamda = fault_para.displacement_ratio

        self.x_fault = np.copy(self.x_grid).astype("float32")
        if folded:
            self.z_fault = np.copy(self.z_fold).astype("float32")
        else:
            self.z_fault = np.copy(self.z_grid).astype("float32")

        d_x_xz = np.zeros_like(self.x_grid).astype("float32")
        fault_label = np.zeros_like(self.z_grid).astype("float32")

        l_x_list, reverse_r_list, d_max_list, theta_list = [], [], [], []
        for _ in range(n):
            l_x_list.append(np.random.uniform(*l_x_range) * self.x_max)
            reverse_r_list.append(np.random.uniform(*reverse_r_range) * self.z_max)
            d_max_list.append(np.random.uniform(*d_max_range) * self.x_max)
            theta_list.append(np.radians(np.random.uniform(dip_range[0], dip_range[1])))

        centers = self._sample_fault_centers(n, reverse_r_list)

        for i in range(n):
            l_x = l_x_list[i]
            reverse_r = reverse_r_list[i]
            d_max = d_max_list[i]
            theta = theta_list[i]
            x0, z0 = centers[i]

            R = np.array(
                [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]],
                dtype="float32",
            )

            global_coor = np.column_stack(
                [(self.x_fault - x0).ravel(order="C"), (self.z_fault - z0).ravel(order="C")]
            )
            local_coor = (R @ global_coor.T).T.astype("float32")

            x_local = local_coor[:, 0].reshape(self.x_fault.shape, order="C")
            z_local = local_coor[:, 1].reshape(self.z_fault.shape, order="C")

            r_x = np.abs(x_local) / l_x
            r_x[r_x > 1] = 1

            f_x = 0

            alpha_xz = (1 - np.abs(z_local - f_x) / reverse_r) ** 2
            alpha_xz[alpha_xz < 0] = 0

            inner = (1 + r_x) ** 2 / 4 - r_x**2
            inner[inner < 0] = 0
            d_x = 2 * d_max * (1 - r_x) * np.sqrt(inner)

            weight = np.zeros_like(self.x_fault, dtype="float32")
            mask_down = (f_x <= z_local) & (z_local < f_x + reverse_r)
            mask_up = (f_x - reverse_r < z_local) & (z_local < f_x)
            weight[mask_up] = lamda
            weight[mask_down] = lamda - 1

            d_x_xz = weight * d_x * alpha_xz

            mask_label = (z_local <= 1 * self.dz) & (z_local >= -1 * self.dz) & (np.abs(d_x_xz) > 0)
            fault_label[mask_label] = 1

            x_local = x_local + d_x_xz

            corr_back = (
                R.T @ np.column_stack([x_local.ravel(order="C"), z_local.ravel(order="C")]).T
                + np.array([[x0], [z0]], dtype="float32")
            ).T.astype("float32")

            self.x_fault = corr_back[:, 0].reshape(self.x_fault.shape, order="C")
            self.z_fault = corr_back[:, 1].reshape(self.z_fault.shape, order="C")

        coords = np.vstack([self.x_fault.ravel() / self.dx, self.z_fault.ravel() / self.dz])

        if data.ndim == 1:
            mean_thickness_ratio = kwargs.get("mean_thickness_ratio", 0.08)
            trace_num = kwargs.get("trace_num", None)
            data = self._blockify_well(data, mean_thickness_ratio, trace_num).T

        data_fault = map_coordinates(data, coords, order=1, mode="nearest")
        data_fault = data_fault.reshape(data.shape)

        return data_fault.T, fault_label.T, d_x_xz.T