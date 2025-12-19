from mp4_tools import (
    get_keyframe_infos,
    read_from_offsets,
    raw_frame_to_image,
    get_mp4_path,
    get_timestamps,
)
from queue import Queue
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import multiprocessing
import numpy as np


@dataclass
class Mp4BufferedReader:
    mount_dir: str = ""
    mp4_name: str = "camera_front_wide120fov.mp4"
    session_id: str = ""
    cache_dir: str = "/tmp/"

    def __post_init__(self):
        print("doing post_init")
        self.mp4_path = get_mp4_path(self.mount_dir, self.mp4_name, self.session_id)
        res = get_keyframe_infos(self.mp4_path, Path(self.cache_dir))
        if res is None:
            raise ImportError(
                f"Could not read keyframe infos for {self.mp4_name} in {self.session_id}"
            )
        (self.kfi, self.h264_info) = res

    def read_to_queue_multi_thread(
        self,
        img_queue: Queue[Any],
        indizes: list[int],
        n_threads: int,
    ):
        multi_indizes = [
            indizes[start_ind::n_threads] for start_ind in range(n_threads)
        ]
        readers = []
        for inds in multi_indizes:
            reader = multiprocessing.Process(
                target=self._read_to_queue, args=(img_queue, inds)
            )
            reader.start()
            readers.append(reader)
        for reader in readers:
            reader.join()
        img_queue.put((None, None))

    def _read_to_queue(
        self,
        img_queue: Queue[Any],
        indizes: list[int],
    ):
        print("start reading")
        kfi = self.kfi.iloc[indizes]
        offsets = kfi["offset"].to_list()
        frame_sizes = kfi["frame_size"].to_list()
        if "timestamps" in self.kfi.columns:
            timestamps = self.kfi["timestamps"]
        else:
            timestamps = None
        frames = read_from_offsets(self.mp4_path, offsets, frame_sizes)
        for ind, frame_cont in zip(indizes, frames):
            print(f"frame number: {ind}")
            img = raw_frame_to_image(frame_cont, self.h264_info)
            img_props = {
                "session_id": self.session_id,
                "cam_name": self.mp4_name[:-4],
                "frame_timestamp": None if timestamps is None else timestamps[ind],
                "frame_number": ind,
            }
            img_queue.put((np.array(img), img_props))
        print("done reading")
