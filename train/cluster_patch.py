"""Правка для кластера с вытеснением: чекпойнт пишется во временный файл и атомарно заменяет старый,
чтобы вытеснение посреди записи не испортило checkpoint.pth. usage: python cluster_patch.py <raster2seq dir>"""

import sys
from pathlib import Path

p = Path(sys.argv[1]) / "util/misc.py"
s = p.read_text()
old = """def save_on_master(*args, **kwargs):
    if is_main_process():
        torch.save(*args, **kwargs)
"""
new = """def save_on_master(obj, path, **kwargs):
    if is_main_process():  # svoya-ml: атомарная запись - при вытеснении остаётся прежний целый файл
        tmp = f"{path}.tmp"
        torch.save(obj, tmp, **kwargs)
        os.replace(tmp, path)
"""
if new not in s:
    assert s.count(old) == 1
    s = s.replace(old, new)
    if "\nimport os\n" not in s:
        s = "import os\n" + s
    p.write_text(s)
print("atomic save ok")
