import argparse
from pathlib import Path

from tools.data_converter import waymo_converter as waymo


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert Waymo validation tfrecords into kitti_format')
    parser.add_argument(
        '--load-dir',
        default='/data2/waymo/waymo_format/tfrecord_validation',
        help='Directory containing raw validation tfrecord files')
    parser.add_argument(
        '--save-dir',
        default='/data2/waymo/kitti_format/training',
        help='KITTI-format training directory where validation frames land')
    parser.add_argument(
        '--kitti-root',
        default='/data2/waymo/kitti_format',
        help='KITTI-format root directory that contains ImageSets')
    parser.add_argument(
        '--workers',
        type=int,
        default=8,
        help='Parallel workers for Waymo2KITTI')
    return parser.parse_args()


def _dump_imageset_file(path, image_ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for image_id in image_ids:
            f.write(f'{image_id}\n')


def _create_waymo_imagesets(kitti_root):
    kitti_root = Path(kitti_root)
    train_velodyne = kitti_root / 'training' / 'velodyne'
    test_velodyne = kitti_root / 'testing' / 'velodyne'
    imageset_dir = kitti_root / 'ImageSets'

    train_ids = []
    val_ids = []
    test_ids = []

    if train_velodyne.exists():
        for path in sorted(train_velodyne.glob('*.bin')):
            image_id = path.stem
            if image_id.startswith('0'):
                train_ids.append(image_id)
            elif image_id.startswith('1'):
                val_ids.append(image_id)

    if test_velodyne.exists():
        test_ids = sorted(path.stem for path in test_velodyne.glob('*.bin'))

    trainval_ids = train_ids + val_ids

    _dump_imageset_file(imageset_dir / 'train.txt', train_ids)
    _dump_imageset_file(imageset_dir / 'val.txt', val_ids)
    _dump_imageset_file(imageset_dir / 'test.txt', test_ids)
    _dump_imageset_file(imageset_dir / 'trainval.txt', trainval_ids)
    _dump_imageset_file(imageset_dir / 'train_all.txt', train_ids)
    _dump_imageset_file(imageset_dir / 'val_all.txt', val_ids)
    _dump_imageset_file(imageset_dir / 'test_all.txt', test_ids)
    _dump_imageset_file(imageset_dir / 'trainval_all.txt', trainval_ids)


def main():
    args = parse_args()
    converter = waymo.Waymo2KITTI(
        args.load_dir,
        args.save_dir,
        prefix='1',
        workers=args.workers,
        test_mode=False,
        save_images=False)
    converter.convert()
    _create_waymo_imagesets(args.kitti_root)
    print('UPDATED_IMAGESETS', args.kitti_root)


if __name__ == '__main__':
    main()
