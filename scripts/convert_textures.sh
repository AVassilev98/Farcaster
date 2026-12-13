#!/bin/sh
# Converts every PNG in the given texture directories into a GPU-ready .ktx2
# file next to it: BC7 with a full mip chain, uncompressed, so the renderer
# can copy the levels straight to the GPU without any library.
#
# Each texture takes two steps: `ktx create` encodes the PNG to UASTC and
# builds the mips (slow, ~48 s for a 4K texture), then `ktx transcode`
# turns that into BC7 (~0.3 s).
#
# *_BaseColor.png is colour data and is stored as sRGB. Everything else
# (normal, roughness/metalness, opacity, masks) is stored as linear data.
#
# A .ktx2 that is already BC7 and newer than its PNG is skipped, so an
# interrupted run picks up where it left off. One that is newer but still
# UASTC (from an older version of this script) is only transcoded.
#
# Usage: convert_textures.sh <path-to-ktx> <texture-dir>...
set -eu

if [ $# -lt 2 ]; then
    echo "usage: $0 <path-to-ktx> <texture-dir>..." >&2
    exit 2
fi

KTX=$1
shift
JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)

find "$@" -maxdepth 1 -type f -name '*.png' -print0 |
    xargs -0 -n 1 -P "$JOBS" sh -c '
        set -eu
        ktx=$1
        png=$2
        out=${png%.*}.ktx2
        uastc=$out.uastc.tmp

        if [ "$out" -nt "$png" ]; then
            if "$ktx" info "$out" | grep -q "^vkFormat: VK_FORMAT_BC7_"; then
                exit 0
            fi
            # Up to date, but UASTC: only the quick transcode is needed.
            src=$out
        else
            case "$png" in
                *_BaseColor.png) fmt=R8G8B8A8_SRGB  tf=srgb   ;;
                *)               fmt=R8G8B8A8_UNORM tf=linear ;;
            esac
            "$ktx" create --format "$fmt" --assign-tf "$tf" \
                --encode uastc --uastc-quality 2 \
                --generate-mipmap --threads 1 \
                "$png" "$uastc"
            src=$uastc
        fi

        # Write to a temporary name and rename, so an interrupted run never
        # leaves a half-written .ktx2 behind.
        "$ktx" transcode --target bc7 "$src" "$out.tmp"
        mv "$out.tmp" "$out"
        rm -f "$uastc"
        echo "  converted $(basename "$out")"
    ' sh "$KTX"
