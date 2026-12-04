"""Extract only the wanted files from a .tgz archive read from standard input.

nuScenes ships as ten ~30 GB parts with training and validation frames mixed
together. Evaluating on the validation split needs under a fifth of them. This
reads one archive as a stream, writes the files named in the list, and throws
the rest away, so the full archive never touches the disk.

Usage:
  curl -sL <url of one .tgz> | python fetch_listed_files.py <list.txt> <dest dir>

<list.txt> holds one path per line, relative to the dataset root, for example
samples/CAM_FRONT/xxx.jpg. Files already present with a non-zero size are skipped,
so an interrupted run can be repeated.

Prints one summary line. Exit code 0 means the whole archive was read.
"""
import os
import sys
import tarfile

list_path, dest = sys.argv[1], sys.argv[2]

with open(list_path) as f:
    wanted = {line.strip() for line in f if line.strip()}

written = skipped = seen = 0
bytes_written = 0

with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tar:
    for member in tar:
        if not member.isfile():
            continue
        seen += 1
        name = member.name
        if name.startswith("./"):
            name = name[2:]
        if name not in wanted:
            continue
        out_path = os.path.join(dest, name)
        if os.path.exists(out_path) and os.path.getsize(out_path) == member.size:
            skipped += 1
            continue
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        src = tar.extractfile(member)
        tmp_path = out_path + ".part"
        with open(tmp_path, "wb") as out:
            while True:
                chunk = src.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_path, out_path)
        written += 1
        bytes_written += member.size

print(
    "archive files seen: %d | wanted and written: %d (%.1f MB) | already present: %d"
    % (seen, written, bytes_written / 1e6, skipped)
)
