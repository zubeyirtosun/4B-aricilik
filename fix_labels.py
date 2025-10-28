import os
import glob
import shutil

# Label dosyalarının bulunduğu klasörler
label_dirs = [
    'honeycomb_dataset/labels/train',
    'honeycomb_dataset/labels/val',
    'honeycomb_dataset/labels/test'
]

def fix_label_file(label_path):
    with open(label_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    fixed_lines = []
    changed = False
    for line in lines:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] != '0':
            parts[0] = '0'
            changed = True
        fixed_lines.append(' '.join(parts) + '\n')
    if changed:
        # Yedekle
        shutil.copy(label_path, label_path + '.bak')
        with open(label_path, 'w', encoding='utf-8') as f:
            f.writelines(fixed_lines)
        print(f"Düzeltildi: {label_path}")

if __name__ == "__main__":
    for label_dir in label_dirs:
        if not os.path.exists(label_dir):
            continue
        for label_path in glob.glob(os.path.join(label_dir, '*.txt')):
            fix_label_file(label_path)
    print("Tüm label dosyaları kontrol edildi ve gerekirse düzeltildi. Yedekler .bak uzantılı olarak kaydedildi.") 