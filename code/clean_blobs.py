import os
hub = os.path.expanduser('~/.cache/huggingface/hub')
blobs = os.path.join(hub, 'blobs')
used = set()
for root, dirs, files in os.walk(hub):
    if root.startswith(blobs):
        continue
    for f in files:
        p = os.path.join(root, f)
        if os.path.islink(p):
            used.add(os.path.realpath(p))
keep = orphan = 0
orphans = []
for root, dirs, files in os.walk(blobs):
    for f in files:
        p = os.path.realpath(os.path.join(root, f))
        s = os.path.getsize(p)
        if p in used:
            keep += s
        else:
            orphan += s
            orphans.append(p)
            print(f"{s/1e9:6.2f} GB  {os.path.basename(p)}")
print(f"\nkept (linked by LLaVA etc.): {keep/1e9:.1f} GB")
print(f"unlinked, will delete:        {orphan/1e9:.1f} GB")
if orphans and input("Delete the unlinked files? [y/N] ").strip().lower() == "y":
    for p in orphans:
        os.remove(p)
    print("deleted")
