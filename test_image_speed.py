import time
from mp4_image_reader import Mp4BufferedReader
from queue import Queue
from multiprocessing import Manager
from multiprocessing.managers import SharedMemoryManager
from concurrent.futures import ProcessPoolExecutor
import numpy as np


def get_img(img_queue: Queue):
    while True:
        (img, img_props) = img_queue.get()
        if img is None:
            break
        mean_value = np.array(img).mean()
        print(f"{mean_value=}, timestamp: {img_props['frame_timestamp']}")


# def process_image(img_list: list) -> float:


def main():
    t_s = time.time()
    session_id = "b5e53d9e-1cf0-4f1b-a4db-2736aaa82772"
    mount_dir = "/mnt/gs"
    mp4_name = "camera_front_wide_120fov.mp4"
    mp4_reader = Mp4BufferedReader(mount_dir, mp4_name, session_id)
    indizes = list(range(0, 3000, 30))
    img_queue = Manager().Queue(maxsize=4)
    with ProcessPoolExecutor(2) as executor:
        fut_readers = executor.submit(
            mp4_reader.read_to_queue_multi_thread, img_queue, indizes, 4
        )
        fut_process = executor.submit(get_img, img_queue)
        _res_reader = fut_readers.result()
        _res_process = fut_process.result()

    print(f"done in {time.time() - t_s:.2f}")


if __name__ == "__main__":
    # cProfile.run('main()', sort="cumtime", filename="output.prof")
    main()
