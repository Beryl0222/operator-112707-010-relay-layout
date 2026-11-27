"""读取合成的交换资料并显示张量清单。"""
from pathlib import Path
import json

import numpy as np

SOURCE = Path(__file__).resolve().parent / "samples"


def read_materials():
    """读取记录，按只读内存映射打开张量。"""
    metadata = json.loads((SOURCE / "request.json").read_text(encoding="utf-8"))
    arrays = {
        path.stem: np.load(path, mmap_mode="r", allow_pickle=False)
        for path in sorted(SOURCE.glob("*.npy"))
    }
    return metadata, arrays


def main():
    """显示采集记录数及张量的形状、类型和字节数。"""
    metadata, arrays = read_materials()
    print(f"交换记录 {len(metadata['events'])} 条")
    for name, array in arrays.items():
        print(f"{name} 形状 {array.shape} 类型 {array.dtype} 字节 {array.nbytes}")


if __name__ == "__main__":
    main()
