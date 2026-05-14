from glob import glob
import torch
import torchvision
import os

class DataModule:
    def __init__(
        self,
        train_dir: str,
        test_dir: str,
        img_suffix: str = ".png",
    ):
        self.train_dir = train_dir
        self.test_dir = test_dir
        self.img_suffix = img_suffix

    def train_entries(self):
        pathname = os.path.join(self.train_dir, f"*{self.img_suffix}")
        entries = glob(pathname)
        return Entries(entries)

    def test_entries(self):
        pathname = os.path.join(self.test_dir, f"*{self.img_suffix}")
        entries = glob(pathname)
        return Entries(entries)

class Entries:
    def __init__(
        self,
        file_list: list[str],
    ):
        self._current = 0
        self.file_list = file_list

    def __len__(self):
        return len(self.file_list)

    def __iter__(self):
        self._current = 0
        return self

    def __next__(self):
        if self._current == self.__len__():
            raise StopIteration()
        ret = self._current
        self._current += 1
        return self.__getitem__(ret)

    def _read_image(self, path: str):
        img = torchvision.io.read_image(path)
        if img.dtype != torch.float32: #type: ignore
            max_value = torch.iinfo(img.dtype).max #type: ignore
            img = img.float() / max_value
        return img
        
    def __getitem__(self, index: int):
        path = self.file_list[index]
        img = self._read_image(path)

        return {"path": path, "img": img}