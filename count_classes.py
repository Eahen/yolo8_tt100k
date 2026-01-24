import os

label_dir = r"E:\yolo8_tt100k\dataes\labels"

class_ids = set()

for split in ["train", "val"]:
    split_dir = os.path.join(label_dir, split)
    for name in os.listdir(split_dir):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(split_dir, name), "r") as f:
            for line in f:
                if line.strip():
                    class_id = int(line.split()[0])
                    class_ids.add(class_id)

print("类别ID集合:", sorted(class_ids))
print("类别数 nc =", max(class_ids) + 1)
