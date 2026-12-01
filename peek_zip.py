import collections
import zipfile

p = "D:/cp_dan/irvis_kmod/data_raw/flir_aligned.zip"
z = zipfile.ZipFile(p)
info = z.infolist()
print("entries:", len(info))
tot = sum(i.file_size for i in info)
print("uncompressed: %.2f GB" % (tot / 2**30))
ext = collections.Counter(i.filename.rsplit(".", 1)[-1].lower() for i in info if "." in i.filename)
print("exts:", dict(ext.most_common(8)))
roots = collections.Counter(i.filename.split("/")[0] for i in info)
print("top-level:", dict(roots.most_common(10)))
dirs = collections.Counter("/".join(i.filename.split("/")[:2]) for i in info if "/" in i.filename)
print("second level:", dict(dirs.most_common(12)))
print("")
for i in info[:10]:
    print("  %-62s %9.1f KB" % (i.filename, i.file_size / 1024))
print("  ...")
for i in info[-5:]:
    print("  %-62s %9.1f KB" % (i.filename, i.file_size / 1024))