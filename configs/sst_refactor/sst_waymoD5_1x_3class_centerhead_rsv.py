import math

_base_ = [
    './sst_waymoD5_1x_3class_centerhead.py',
]

custom_imports = dict(
    imports=['mmdet3d.core.hook.grad_accum_hook'],
    allow_failed_imports=False,
)


def _s_of_r(r, r_far, s_max, beta):
    return 1.0 + (s_max - 1.0) * math.exp(-beta * r / max(r_far, 1e-6))


def _warp_xy(x, y, rsv_cfg):
    scale = _s_of_r(math.hypot(x, y), rsv_cfg['r_far'], rsv_cfg['s_max'],
                    rsv_cfg['beta'])
    return x * scale, y * scale


def _compute_rsv_range(point_cloud_range, rsv_cfg):
    x_min, y_min, z_min, x_max, y_max, z_max = point_cloud_range
    corners = [
        (x_min, y_min),
        (x_min, y_max),
        (x_max, y_min),
        (x_max, y_max),
    ]
    warped_corners = [_warp_xy(x, y, rsv_cfg) for x, y in corners]
    u_coords = [u for u, _ in warped_corners]
    v_coords = [v for _, v in warped_corners]
    return [
        min(u_coords),
        min(v_coords),
        z_min,
        max(u_coords),
        max(v_coords),
        z_max,
    ]


def _compute_grid_size(point_cloud_range, voxel_size):
    return [
        int(round((point_cloud_range[i + 3] - point_cloud_range[i]) /
                  voxel_size[i])) for i in range(3)
    ]


voxel_size = (0.32, 0.32, 6)
world_point_cloud_range = [-74.88, -74.88, -2, 74.88, 74.88, 4]
rsv_cfg = dict(
    enabled=True,
    r_far=50.0,
    s_max=2.0,
    beta=1.5,
    eps=1e-6,
    world_point_cloud_range=world_point_cloud_range,
)
point_cloud_range = _compute_rsv_range(world_point_cloud_range, rsv_cfg)
grid_size = _compute_grid_size(point_cloud_range, voxel_size)
sparse_shape = tuple(grid_size)
output_shape = grid_size[:2]
post_center_margin = 5.12
bbox_post_center_range = [
    point_cloud_range[0],
    point_cloud_range[1],
    -10.0,
    point_cloud_range[3],
    point_cloud_range[4],
    10.0,
]
test_post_center_limit_range = [
    point_cloud_range[0] - post_center_margin,
    point_cloud_range[1] - post_center_margin,
    -10.0,
    point_cloud_range[3] + post_center_margin,
    point_cloud_range[4] + post_center_margin,
    10.0,
]

del math
del _s_of_r
del _warp_xy
del _compute_rsv_range
del _compute_grid_size

model = dict(
    rsv_cfg=rsv_cfg,
    voxel_layer=dict(
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
    ),
    voxel_encoder=dict(
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
    ),
    middle_encoder=dict(
        sparse_shape=sparse_shape,
    ),
    backbone=dict(
        output_shape=output_shape,
        checkpoint_blocks=[],
    ),
    bbox_head=dict(
        rsv_cfg=rsv_cfg,
        bbox_coder=dict(
            post_center_range=bbox_post_center_range,
            voxel_size=voxel_size[:2],
            pc_range=point_cloud_range[:2],
        ),
    ),
    train_cfg=dict(
        grid_size=grid_size,
        voxel_size=voxel_size,
        point_cloud_range=point_cloud_range,
    ),
    test_cfg=dict(
        post_center_limit_range=test_post_center_limit_range,
        pc_range=point_cloud_range[:2],
        voxel_size=voxel_size[:2],
    ),
)

data = dict(
    samples_per_gpu=2,
    train=dict(
        dataset=dict(
            load_interval=1,
        ),
    ),
)

optimizer_config = dict(
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=2,
    grad_clip=dict(max_norm=10, norm_type=2),
)
