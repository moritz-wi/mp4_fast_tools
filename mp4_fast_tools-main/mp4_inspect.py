from pathlib import Path
import struct
from icecream import ic
from dataclasses import dataclass
import typing as _t
import sys
import numpy as np

# ic.disable()

BOX_HEADER = ">I4s"
STXX = ">B3sI"  # same for STSS, STCO, STSD, CO64
STSZ = ">B3sxxxxI"


def create_decode_stxx(entry_type: str, header_fmt: str) -> _t.Callable:
    def decode_stxx(buffer) -> list[tuple[int]]:
        header_size = struct.calcsize(header_fmt)
        _b_ver, _flags, num_entries = struct.unpack(header_fmt, buffer[:header_size])
        entry_tup = struct.iter_unpack(entry_type, buffer[header_size:])
        entries = list(entry_tup)
        assert len(entries) == num_entries, "wrong number of offsets STXX/CO64 chunk"
        return entries

    return decode_stxx


def find_h264_info(buffer: bytes) -> _t.Optional[bytes]:
    pos = buffer.find(b"avcC")
    if pos >= 4:
        (size,) = struct.unpack(">I", buffer[(pos - 4) : pos])
        return buffer[(pos - 4) : (pos - 4 + size)]


box_infos = {
    b"ader": None,
    b"avc1": None,
    b"avcc": None,
    b"avcC": None,
    b"cslg": None,
    b"ctts": None,
    b"dfl8": None,
    b"dinf": None,
    b"dref": None,
    b"edts": None,
    b"elst": None,
    b"ef_r": None,
    b"ef_t": None,
    b"ftyp": None,
    b"hdlr": None,
    b"iods": None,
    b"mdat": None,
    b"mdhd": None,
    b"mdia": None,
    b"minf": None,
    b"moof": None,
    b"moov": None,
    b"mvex": None,
    b"mvhd": None,
    b"prhd": None,
    b"proj": None,
    b"sidx": None,
    b"st3d": None,
    b"stbl": None,
    b"stco": create_decode_stxx(">I", STXX),
    b"co64": create_decode_stxx(">Q", STXX),
    b"stsc": create_decode_stxx(">III", STXX),
    b"stsd": find_h264_info,
    b"stss": create_decode_stxx(">I", STXX),
    b"stsz": create_decode_stxx(">I", STSZ),
    b"stts": None,
    b"sv3d": None,
    b"svhd": None,
    b"tamp": None,
    b"tkhd": None,
    b"trak": None,
    b"url ": None,
    b"uuid": None,
    b"vmhd": None,
    b"ytmp": None,
}


@dataclass
class Mp4Box:
    fourcc: str
    size: int
    cont: _t.Union[list["Mp4Box"], bytes]
    num_elements: int


def get_element(box_list: list[Mp4Box], el_names: list[bytes]) -> _t.Optional[Mp4Box]:
    for bb in box_list:
        if isinstance(bb, Mp4Box):
            if bb.fourcc in el_names:
                return bb
            else:
                res = get_element(_t.cast(list[Mp4Box], bb.cont), el_names)
                if res:
                    return res


def read_moov_box(buffer: bytes) -> tuple[int, list]:
    pos = 0
    moov_cont = []
    while pos < len(buffer):
        (size, fourcc) = struct.unpack_from(BOX_HEADER, buffer, pos)
        if fourcc in box_infos.keys():
            if box_infos[fourcc]:
                cont = box_infos[fourcc](buffer[(pos + 8) : (pos + size)])
                moov_cont.append(Mp4Box(fourcc, size, cont, len(cont)))
            else:
                _, sub_cont = read_moov_box(buffer[(pos + 8) : (pos + size)])
                moov_cont.append(Mp4Box(fourcc, size, sub_cont, 0))
            pos += size
        else:
            pos = len(buffer)
    return (pos, moov_cont)


def calc_frame_offsets(stco, stsz, stsc):
    """
    calculate the bytes offset of all individual frames. stsc will be used to check
    the mapping of the frames to the data chunks. This function uses a heuristic to
    calculate the chunk matching since stsc is sometimes missing parts.
    """
    frame_offs = np.zeros(len(stsz), dtype=np.int64)
    chunk_idx = 0
    (off,) = stco[0]
    n_frames_in_chunk = 0
    for idx, (fs,) in enumerate(stsz):
        if chunk_idx < (len(stco) - 1) and off + fs > stco[chunk_idx + 1][0]:
            chunk_idx += 1
            (off,) = stco[chunk_idx]
            # check if number of frames matches stsc info
            n_frames = [nf for ii, nf, _ in stsc if ii == chunk_idx]
            if n_frames:
                assert n_frames[0] == n_frames_in_chunk, (
                    f"wrong number of frames ({n_frames_in_chunk}) in chunk {chunk_idx + 1} - expected {stsc[chunk_idx + 1][1]}"
                )
            n_frames_in_chunk = 0
        frame_offs[idx] = off
        off += fs
        n_frames_in_chunk += 1
    return frame_offs


def main(file_path: Path):
    # fs = KaitaiStream(open(file_path, "rb"))
    # mp4 = Mp4(fs)
    cont = bytearray(open(file_path, "rb").read())
    _, moov_cont = read_moov_box(cont)
    ic(moov_cont)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: mp4_inspect path_to_moov")
        exit(-1)
    file_path = Path(sys.argv[1])
    if file_path.exists():
        main(file_path)
