#!/bin/bash
# Download and unpack FMD's five confocal sets into ./dataset, replacing download_dataset.sh,
# whose Google Drive workaround no longer works. Run from the denoising/ folder:
#
#     pip install gdown          # once, in the ee513 environment
#     bash download_confocal.sh
#
# Google Drive IDs are copied from the authors' download_dataset.sh.

set -e
mkdir -p dataset
rm -f dataset/*.tar                      # the 2.4 kB HTML pages the old script saved

ids=(
  "Confocal_BPAE_B 1juaumcGn5QlFRXRQyrqfbZBhF7oX__iW"
  "Confocal_BPAE_G 1Zofz11VmI1JfRIMF7rq40RVjpzM6A9vg"
  "Confocal_BPAE_R 1QoD_vMvFdFg7yREfen3t-SGLFcnLg9YQ"
  "Confocal_FISH   1SxmsythWfxnfKJfGWpT_7Adebi8jUK98"
  "Confocal_MICE   11aflcrcatFRkv7EabjWjdlpT0DYRbUDZ"
)

for pair in "${ids[@]}"; do
  read -r name id <<< "$pair"
  if [ -d "dataset/$name" ]; then
    echo "$name already unpacked, skipping"
    continue
  fi
  tar_file="dataset/$name.tar"
  echo "Downloading $name..."
  gdown "$id" -O "$tar_file"
  # A real archive is hundreds of kB at least; a few kB means Drive sent a web page instead.
  if [ "$(wc -c < "$tar_file")" -lt 100000 ]; then
    echo "  $tar_file is only $(wc -c < "$tar_file") bytes: Drive sent a web page, not the archive."
    echo "  Stopping. Download it in a browser instead (see the notes in the chat)."
    exit 1
  fi
  echo "Unpacking $name..."
  tar -xf "$tar_file" -C dataset
  rm "$tar_file"
done

echo
du -sh dataset
ls dataset
