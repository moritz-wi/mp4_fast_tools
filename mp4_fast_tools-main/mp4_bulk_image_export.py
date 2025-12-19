from mp4_tools import (
    get_keyframe_infos,
    read_from_offsets,
    raw_frame_to_image,
    get_image_list,
    get_mp4_path,
    REQUIRED_COLS,
)
from glob import glob
import logging
from pathlib import Path
import pandas as pd
from argparse import ArgumentParser
import concurrent.futures as cf

logger = logging.getLogger(__name__)


def frame_number_to_keyframe(frame_number: int) -> int:
    KEY_FRAME_PERIOD = 5
    return (frame_number // KEY_FRAME_PERIOD) * KEY_FRAME_PERIOD


def extract_images(
    mp4_name: str,
    mount_point: str,
    cache_dir: Path,
    image_list: pd.DataFrame,
    session_id: str,
    output_dir: Path,
) -> bool:
    res = get_keyframe_infos(get_mp4_path(mount_point, mp4_name, session_id), cache_dir)
    if res is None:
        return False
    (frame_info, h264_info) = res
    if frame_info.empty or not h264_info:
        raise ImportError
    frame_numbers = (image_list[image_list["session_id"] == session_id])[
        "frame_number"
    ].tolist()
    frame_numbers = list(map(frame_number_to_keyframe, frame_numbers))
    frame_info = frame_info.iloc[frame_numbers]
    offsets = frame_info["offset"].to_list()
    sizes = frame_info["frame_size"].to_list()
    mp4_path = glob(mount_point + "/" + session_id + "/**/" + mp4_name)[0]
    logger.info(f"opening mp4 file: {mp4_path}")
    frames = read_from_offsets(Path(mp4_path), offsets, sizes)
    for frame_number, frame_cont in zip(frame_numbers, frames):
        output_path = output_dir / f"{session_id}_{frame_number:06d}.jpg"
        if not output_path.exists():
            logger.info(f"writing image {output_path}")
            fr = raw_frame_to_image(frame_cont, h264_info)
            fr.save(output_path, quality=95)
    return True


if __name__ == "__main__":
    # process input arguments
    parser = ArgumentParser()
    parser.add_argument(
        "--session_dir",
        help="directory in which the directories for the individual sessions (name = session_id) are located.",
    )
    parser.add_argument(
        "--mp4_cache_dir", help="directory, where mp4 moov information are cached"
    )
    parser.add_argument(
        "--image_list",
        help="parquet file that contains at least the following columns:"
        + " ".join(REQUIRED_COLS),
    )
    parser.add_argument(
        "--output_dir", help="directory, where output images are stored"
    )

    args = parser.parse_args()
    mount_point = args.session_dir
    assert Path(mount_point).exists(), f"session directory not found at {mount_point}"
    cache_dir = Path(args.mp4_cache_dir)
    assert cache_dir.exists(), f"cache directory not found at {cache_dir}"
    image_list = get_image_list(Path(args.image_list))
    assert not image_list.empty, (
        f"problem loading requested images from {args.image_list}"
    )
    output_dir = Path(args.output_dir)
    assert output_dir.exists(), f"image output dir not found at {output_dir}"
    # prepare logging
    logging.basicConfig(
        format="%(asctime)s %(levelname)-8s %(message)s",
        filename=(output_dir / "log.txt"),
        filemode="a",
        level=logging.INFO,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logger.info(f"starting with image list {args.image_list}")
    session_ids = set(image_list["session_id"].to_list())
    logger.info(f"number of sessions: {len(session_ids)}")
    logger.info(f"number of images: {image_list.shape[0]}")
    # TODO: read required file name from table
    mp4_name = "camera_front_wide_120fov.mp4"

    def extract_images_from_session(session_id):
        logger.info(f"starting with session {session_id}")
        extract_images(
            mp4_name, mount_point, cache_dir, image_list, session_id, output_dir
        )

    executor = cf.ProcessPoolExecutor(16)
    fut = [
        executor.submit(extract_images_from_session, session_id)
        for session_id in session_ids
    ]
    fut, _ = cf.wait(fut)
    _res = [r.result() for r in fut]
    # call the results - otherwise exceptions raised during execution will be invisible
    logger.info(f"completed image list {args.image_list}")
