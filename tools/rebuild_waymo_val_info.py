import argparse
from pathlib import Path

import mmcv

from tools.data_converter.kitti_converter import (_calculate_num_points_in_gt,
                                                  _read_imageset_file)
from tools.data_converter.kitti_data_utils import get_waymo_image_info


def parse_args():
    parser = argparse.ArgumentParser(
        description='Rebuild Waymo validation info from existing kitti_format')
    parser.add_argument(
        '--data-path',
        default='/data2/waymo/kitti_format',
        help='Path to the converted Waymo kitti_format directory')
    parser.add_argument(
        '--max-sweeps',
        type=int,
        default=5,
        help='Number of historical sweeps stored in the info file')
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data_path)
    imageset_folder = data_path / 'ImageSets'
    val_img_ids = _read_imageset_file(str(imageset_folder / 'val.txt'))
    print(f'VAL_IDS {len(val_img_ids)}')

    waymo_infos_val = get_waymo_image_info(
        str(data_path),
        training=True,
        velodyne=True,
        calib=True,
        pose=True,
        image_ids=val_img_ids,
        relative_path=True,
        max_sweeps=args.max_sweeps)
    _calculate_num_points_in_gt(
        str(data_path),
        waymo_infos_val,
        True,
        num_features=6,
        remove_outside=False)

    out_path = data_path / 'waymo_infos_val.pkl'
    mmcv.dump(waymo_infos_val, out_path)
    print(f'SAVED {out_path} {out_path.stat().st_size}')


if __name__ == '__main__':
    main()
