from pathlib import Path
import struct
import os
import typing as _t
import numpy as np
import pandas as pd
from mp4_inspect import read_moov_box, get_element, calc_frame_offsets, Mp4Box
from glob import glob
import av
import io
from pathlib import Path
import logging
from PIL import Image
import csv

# ic.disable()
logger = logging.getLogger(__name__)

N_PREFIX_BYTES = 100

N_BYTES_MOOV = (
    10 * 1024**2
)  # TODO: this seems to be working for IDC6 recordings - maybe there is space for optimization

REQUIRED_COLS = ["session_id", "frame_number", "cam_name"]


def get_nal_annexb(path: Path) -> list[bytes]:
    # relevant patterns
    p1 = b"\x00\x00\x00\x01"
    p2 = b"\x00\x00\x01"
    f_cont = open(path.absolute(), "rb").read(N_PREFIX_BYTES)
    nal_positions = []
    for idx in range(N_PREFIX_BYTES - 4):
        sub = f_cont[idx : (idx + 4)]
        if sub == p1:
            nal_positions.append((idx, 4))
        elif sub[1:4] == p2:
            nal_positions.append((idx + 1, 3))
    nals = []
    for idx in range(len(nal_positions) - 1):
        nals.append(f_cont[sum(nal_positions[idx]) : nal_positions[idx + 1][0]])
    return nals


def get_nal_avcc(raw_in: bytes) -> list:
    nals = []
    pos = 0
    while pos < N_PREFIX_BYTES - 4:
        nal_size = struct.unpack(">I", raw_in[pos : pos + 4])[0]
        if pos + 4 + nal_size <= len(raw_in):
            nals.append(raw_in[pos + 4 : pos + 4 + nal_size])
        pos += nal_size + 4
    return nals


def h264_avcc_to_annex_b(raw_in: bytes, h264_info: bytes) -> bytes:
    nals = get_nal_avcc(raw_in)
    # structure of h264_info - as far as I was able to deduce
    # I32 - size
    # 4x char - "avcC"
    # 5 bytes of additional information --> this also contains infos about SPS and PPS, which I assume to be fixed
    # U8 - #E0 + number of PPS entries
    # I16 - sps size
    # sps size bytes - SPS content
    # I8 - number of PPS entries
    # I16 - pps size
    # pps size bytes - PPS content
    num_sps = struct.unpack_from("B", h264_info, 13)[0] - 0xE0
    assert num_sps == 1, "unexpected multiple sps entries in h264 info"
    (sps_size,) = struct.unpack_from(">h", h264_info, 14)
    sps = h264_info[16 : (16 + sps_size)]
    nals.insert(-2, sps)
    (num_pps,) = struct.unpack_from("b", h264_info, 16 + sps_size)
    assert num_pps == 1, "unexpected multiple pps entries in h264 info"
    (pps_size,) = struct.unpack_from(">h", h264_info, 16 + sps_size + 1)
    pps = h264_info[(16 + sps_size + 3) : (16 + sps_size + 3 + pps_size)]
    nals.insert(-2, pps)
    nals.insert(0, b"")
    return b"\x00\x00\x00\x01".join(nals)


def get_moov_box(file_path: Path, n_bytes_from_eos: int = 0) -> _t.Optional[bytes]:
    """
    get moov atom from file_path.
    @input: n_bytes_from_eos <- if provided, only the last n_bytes_from_eos bytes are searched
    @result: None or content of moov box
    """
    with open(file_path, "rb") as fid:
        if n_bytes_from_eos:
            fid.seek(-n_bytes_from_eos, os.SEEK_END)
        data = fid.read()
    pos = data.find(b"moov")
    assert pos >= 4, f"moov atom not found in {file_path}"
    # get size and then copy the moov atom
    moov_size = struct.unpack(">I", data[pos - 4 : pos])[0]
    return data[pos - 4 : pos - 4 + moov_size]


def unpack_element(moov_cont: list[Mp4Box], names: list[bytes]) -> Mp4Box:
    el = get_element(moov_cont, names)
    if el is None:
        raise NameError(f"could not find element(s) {names}")
    return el


StructList = list[tuple[int]]
BoxCont = list[Mp4Box] | bytes | StructList


def get_timestamps(mp4_path: Path) -> np.typing.NDArray[np.uint64] | None:
    mp4_timestamps = Path(str(mp4_path) + ".timestamps")
    if mp4_timestamps.exists():
        ts_csv = list(csv.reader(open(mp4_timestamps, "r"), delimiter="\t"))
        ts = np.zeros(
            shape=[
                len(ts_csv),
            ],
            dtype=np.uint64,
        )
        ts[[int(rr[0]) for rr in ts_csv]] = [np.uint64(rr[1]) for rr in ts_csv]
        assert len(ts) == len(ts_csv), (
            "indizes in timestamp file are skipping - Please implement interpolation!"
        )
        return ts


def get_keyframe_infos(
    mp4_path: Path, cache_dir: Path
) -> _t.Optional[tuple[pd.DataFrame, bytes]]:
    # check, if keyframe information has already been stored
    # cache_file = cache_dir / session_id / Path(mp4_name).with_suffix("parquet")
    # TODO: enable caching and add file for h264 avcC info
    # TODO: add timestamp information, if available
    # if cache_file.exists():
    #     logger.info(f"using cache file for mp4 infos: {cache_file}")
    #     return pd.read_parquet(cache_file)
    try:
        mb = get_moov_box(mp4_path, N_BYTES_MOOV)
        if mb is None:
            raise ImportError(f"could not find moov box in file {mp4_path}")
        _, moov_cont = read_moov_box(mb)
        el = get_element(moov_cont, [b"stss"])
        stss = unpack_element(moov_cont, [b"stss"]).cont  # keyframe indizes
        stsz = unpack_element(moov_cont, [b"stsz"]).cont  # frame sizes
        stco = unpack_element(moov_cont, [b"stco", b"co64"]).cont  # chunk offsets
        stsc = unpack_element(moov_cont, [b"stsc"]).cont  # frame to chunk mapping
        stsd = unpack_element(moov_cont, [b"stsd"]).cont
        frame_offset = calc_frame_offsets(stco, stsz, stsc)
        frame_size = np.array([si for (si,) in _t.cast(StructList, stsz)])
        is_iframe = np.zeros((len(frame_size)), dtype=np.bool)
        is_iframe[[idx - 1 for (idx,) in _t.cast(StructList, stss)]] = True
        frame_infos = pd.DataFrame(
            {
                "offset": frame_offset,
                "frame_size": frame_size,
                "is_iframe": is_iframe,
                "mp4_idx": range(1, len(stsz) + 1),
            },
        )
        ts = get_timestamps(mp4_path)
        if not ts is None:
            frame_infos["timestamps"] = ts
        # frame_infos.to_parquet(cache_file)
        return (frame_infos, _t.cast(bytes, stsd))
    except (AttributeError, ImportError, FileExistsError) as e:
        logging.error(f"could not get mp4 infos for {mp4_path} - {e}")


def get_mp4_path(mount_dir, mp4_name, session_id) -> Path:
    mp4_path = glob(mount_dir + "/" + session_id + "/**/" + mp4_name)
    if len(mp4_path) != 1:
        raise FileExistsError(f"found ({len(mp4_path)}) candidates for mp4 file!")
    return Path(mp4_path[0])


def read_from_offsets(
    file_path: Path, offsets: list[int], sizes: list[int]
) -> _t.Generator[bytes, None, None]:
    with open(file_path, "rb") as fid:
        for offset, frame_size in zip(offsets, sizes):
            fid.seek(offset)
            byt = fid.read(frame_size)
            yield byt


def raw_frame_to_image(raw_data: bytes, h264_info: bytes) -> Image.Image:
    byt = io.BytesIO(h264_avcc_to_annex_b(raw_data, h264_info))
    container = av.open(byt, mode="r", format="h264")
    fr = next(container.decode(video=0))
    return fr.to_image()


def get_image_list(path_to_imagetable: Path) -> pd.DataFrame:
    try:
        image_table = pd.read_parquet(path_to_imagetable)
        if set(REQUIRED_COLS).issubset(image_table.columns):
            return image_table
    except pd.errors.ParserError as e:
        logger.error(
            f"encountered error opening parquet file at {path_to_imagetable}: {e}"
        )
    return pd.DataFrame([])
