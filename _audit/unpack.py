import os, sys, zipfile
z = zipfile.ZipFile(r'D:/cp_dan/irvis_kmod/data_raw/SFDFuse.zip')
names = z.namelist()
for tag in ('test_img',):
    hits = [n for n in names if tag in n]
    print('%s: %d entries' % (tag, len(hits)))
    dirs = sorted(set(os.path.dirname(n) for n in hits))
    for d in dirs:
        k = [n for n in hits if os.path.dirname(n) == d]
        print('   %-50s %4d files' % (d, len(k)))
        if k:
            print('      e.g. %s' % os.path.basename(k[0]))
out = r'D:/cp_dan/irvis_kmod/data_raw'
z.extractall(out)
print('extracted to', out)