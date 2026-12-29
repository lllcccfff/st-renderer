from __future__ import annotations

import math

import torch
from fast_gauss import BatchedGaussianRasterizer, GaussianRasterizationSettings

from .gaussians import GaussianBackground, GaussianModelNonrigid, GaussianModelRigid, SkyCubeMap, sh_degree


def _raster_settings(camera, background):
    return GaussianRasterizationSettings(
        image_height=camera["image_height"],
        image_width=camera["image_width"],
        tanfovx=math.tan(camera["FoVx"] * 0.5),
        tanfovy=math.tan(camera["FoVy"] * 0.5),
        bg=background,
        scale_modifier=1.0,
        viewmatrix=camera["world_view_transform"],
        projmatrix=camera["full_proj_transform"],
        campos=camera["camera_center"],
        prefiltered=False,
    )


def _object_degrees(states, *, nonrigid):
    if not states:
        return 0, 0
    if any(len(state) != (16 if nonrigid else 12) for state in states):
        raise ValueError("Object checkpoint type does not match the bounding box order")
    layouts = {(dc.shape[1], rest.shape[1]) for _, dc, rest, *_ in states}
    if len(layouts) != 1:
        raise ValueError(f"Inconsistent object SH layouts: {layouts}")
    dc, rest = layouts.pop()
    # Original 4D nonrigid model stores three blocks of four spatial coefficients.
    if nonrigid and (dc, rest) == (1, 11):
        return 1, 2
    if dc < 1:
        raise ValueError("Missing object DC coefficient")
    return sh_degree(rest + 1), dc - 1


def _temporal_sh(features, timestamp, degree_t):
    # STGS varies only the DC term, using the same Fourier basis as rigid objects.
    i = torch.arange(degree_t + 1, device=features.device, dtype=features.dtype)
    angle = math.pi * timestamp
    basis = torch.where(i.remainder(2) == 0, torch.cos(angle * i), torch.sin(angle * (i + 1)))
    dc = (features[:, :degree_t + 1] * basis[:, None]).sum(dim=1, keepdim=True)
    return torch.cat((dc, features[:, degree_t + 1:]), dim=1)


class StreetGaussianScene:
    def __init__(self, timestamp_range, bounding_boxes):
        self.timestamp_range = timestamp_range
        self.ppisp = None
        self.background = torch.tensor((0, 0, 0), device="cuda", dtype=torch.float32)

        self.bkgd_gaussians = GaussianBackground()
        self.rigid_gaussians = []
        self.nonrigid_gaussians = []
        for bounding_box in bounding_boxes.values():
            if bounding_box.object_type == "rigid":
                self.rigid_gaussians.append(GaussianModelRigid(bounding_box))
            elif bounding_box.object_type == "nonrigid":
                self.nonrigid_gaussians.append(GaussianModelNonrigid(bounding_box))
        self.sky_cubemap = SkyCubeMap(1024)

    @property
    def object_gaussians(self):
        return self.rigid_gaussians + self.nonrigid_gaussians

    def load_model(self, background, objects, skymap):
        states = torch.load(objects, map_location="cpu", weights_only=False)
        if len(states) != len(self.object_gaussians):
            raise ValueError(f"Object checkpoint count {len(states)} != metadata count {len(self.object_gaussians)}")
        split = len(self.rigid_gaussians)
        self.rigid_degree, self.rigid_degree_t = _object_degrees(states[:split], nonrigid=False)
        self.nonrigid_degree, self.nonrigid_degree_t = _object_degrees(states[split:], nonrigid=True)
        self.nonrigid_temporal_dc = split < len(states) and states[split][1].shape[1] > 1
        self.bkgd_gaussians.load_ply(background)
        for gaussian, state in zip(self.object_gaussians, states):
            gaussian.load(state)
        self.sky_cubemap.load(torch.load(skymap, map_location="cpu", weights_only=False))
        self._pack_gaussians()

    def load_ppisp(self, stream, camera_names):
        from ppisp import PPISP, PPISPConfig

        state = torch.load(stream, map_location="cpu", weights_only=True)
        names = state["camera_names"]
        if len(set(names)) != len(names) or set(names) != set(camera_names):
            raise ValueError("PPISP camera names do not match the scene")
        self.camera_names = camera_names
        self.camera_indices = {name: index for index, name in enumerate(names)}
        model = PPISP(len(names), len(state["frame_names"]), PPISPConfig(**state["config"]))
        model.load_state_dict(state["weights"])
        self.ppisp = model.cuda().eval()

    def _apply_ppisp(self, rgb, camera_names):
        names = self.camera_names if camera_names is None else camera_names
        if len(names) != len(rgb):
            raise ValueError("Pass camera_names in render order for partial PPISP camera batches")
        images = rgb.permute(0, 2, 3, 1).float().contiguous()
        return torch.stack([
            self.ppisp(image, camera_idx=self.camera_indices[name], frame_idx=-1)
            for name, image in zip(names, images)
        ]).permute(0, 3, 1, 2)

    def _pack_gaussians(self):
        gaussians = [self.bkgd_gaussians, *self.object_gaussians]
        xyz = []
        scales = []
        rotations = []
        opacities = []
        ts = []
        scale_ts = []
        rotation_rs = []
        gid_map = []
        object_sources = torch.empty((len(self.object_gaussians), 2), device="cuda", dtype=torch.int32)
        gid_start = 0
        rigid_feature_start = 0
        nonrigid_feature_start = 0
        for object_id, gaussian in enumerate(gaussians):
            amount = gaussian.amount
            xyz.append(gaussian.get_xyz())
            scales.append(gaussian.get_scaling())
            rotations.append(gaussian.get_quaternion())
            opacities.append(gaussian.get_opacity().reshape(-1))
            mapping = torch.empty((amount, 2), device="cuda", dtype=torch.int32)
            if gaussian is self.bkgd_gaussians:
                mapping[:, 0] = 0
                mapping[:, 1] = -1
                ts.append(torch.zeros((amount,), device="cuda"))
                scale_ts.append(torch.ones((amount,), device="cuda"))
                rotation_rs.append(torch.zeros((amount, 4), device="cuda"))
            elif isinstance(gaussian, GaussianModelRigid):
                mapping[:, 0] = 1
                mapping[:, 1] = object_id - 1
                object_sources[object_id - 1, 0] = gid_start
                object_sources[object_id - 1, 1] = rigid_feature_start
                rigid_feature_start += amount
                ts.append(torch.zeros((amount,), device="cuda"))
                scale_ts.append(torch.ones((amount,), device="cuda"))
                rotation_rs.append(torch.zeros((amount, 4), device="cuda"))
            else:
                mapping[:, 0] = 2
                mapping[:, 1] = object_id - 1
                object_sources[object_id - 1, 0] = gid_start
                object_sources[object_id - 1, 1] = nonrigid_feature_start
                nonrigid_feature_start += amount
                ts.append(gaussian.get_t().reshape(-1))
                scale_ts.append(gaussian.get_scaling_t().reshape(-1))
                rotation_rs.append(gaussian.get_quaternion_r())
            gid_map.append(mapping)
            gid_start += amount

        def features(group):
            if not group:
                return torch.empty((0, 1, 3), device="cuda")
            return torch.cat([g.get_features() for g in group]).contiguous()

        rigid_features = features(self.rigid_gaussians)
        nonrigid_features = features(self.nonrigid_gaussians)
        self._raw_gaussians = {
            "xyz": torch.cat(xyz).contiguous(),
            "scales": torch.cat(scales).contiguous(),
            "rotations": torch.cat(rotations).contiguous(),
            "opacities": torch.cat(opacities).contiguous(),
            "background_features": self.bkgd_gaussians.get_features(),
            "rigid_features": rigid_features,
            "nonrigid_features": nonrigid_features,
            "ts": torch.cat(ts).contiguous(),
            "scale_ts": torch.cat(scale_ts).contiguous(),
            "rotation_rs": torch.cat(rotation_rs).contiguous(),
            "gid_map": torch.cat(gid_map).contiguous(),
            "object_sources": object_sources,
            "background_feature_stride": self.bkgd_gaussians.get_features().shape[1],
            "rigid_feature_stride": rigid_features.shape[1],
            "nonrigid_feature_stride": nonrigid_features.shape[1],
            "background_degree": self.bkgd_gaussians.max_sh_degree,
            "rigid_degree": self.rigid_degree,
            "rigid_degree_t": self.rigid_degree_t,
            "rigid_max_degree_t": self.rigid_degree_t,
            "nonrigid_degree": self.nonrigid_degree,
            "nonrigid_degree_t": self.nonrigid_degree_t,
        }
        from fast_gauss.street_pipeline import initialize_world

        initialize_world(self._raw_gaussians, self.bkgd_gaussians.amount)

    def get_gaussian_attributes(self, timestamp, extra_bboxes):
        object_count = len(self.object_gaussians)
        object_poses = torch.empty((object_count, 4, 4), device="cuda")
        object_active = torch.zeros((object_count,), device="cuda", dtype=torch.int32)
        for object_id, gaussian in enumerate(self.object_gaussians):
            if gaussian.id in extra_bboxes:
                object_poses[object_id].copy_(extra_bboxes[gaussian.id])
                object_active[object_id] = 1
        raw = self._raw_gaussians | {
            "object_poses": object_poses,
            "object_active": object_active,
            "timestamp": (timestamp - self.timestamp_range[0]) / (self.timestamp_range[1] - self.timestamp_range[0]),
        }

        if self.nonrigid_temporal_dc:
            sh = _temporal_sh(raw["nonrigid_features"], raw["timestamp"], self.nonrigid_degree_t)
            raw.update(nonrigid_features=sh, nonrigid_feature_stride=sh.shape[1], nonrigid_degree_t=0)
        return raw

    @torch.no_grad()
    def render_batch(self, timestamp, camera_params, ray_d, extra_bboxes, *, camera_names=None):
        raw = self.get_gaussian_attributes(timestamp, extra_bboxes)
        rasterizer = BatchedGaussianRasterizer(
            [_raster_settings(camera, self.background) for camera in camera_params],
            init_buffer_size=raw["xyz"].shape[0],
            init_texture_size=[camera_params[0]["image_height"], camera_params[0]["image_width"]],
            tex_dtype=torch.float16,
        )
        rgb, alpha = rasterizer.render_street(raw)
        if hasattr(self, "sky_cubemap"):
            rgb = torch.lerp(self.sky_cubemap(ray_d), rgb, alpha)
        if self.ppisp is not None:
            rgb = self._apply_ppisp(rgb, camera_names)
        image = rgb.detach().clamp(0, 1).mul(255).byte().permute(0, 2, 3, 1)
        host_image = torch.empty_like(image, device="cpu", pin_memory=True)
        host_image.copy_(image, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return host_image.numpy()
