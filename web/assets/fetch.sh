#!/usr/bin/env bash
# Re-download the ORIGINAL third-party files behind web/public/assets/ and check them against pinned SHA-256 sums.
# It only downloads and verifies; it never runs anything from the downloads.
# The processed files in web/public/assets/ were made from these originals (see CREDITS.md, "Changes").
#
# Usage:  bash web/assets/fetch.sh [target-dir]     (default: ~/.cache/tiny-earth-assets; keep it out of git)
# Needs:  bash, curl, sha256sum (or shasum), python3 (only to read small JSON replies from itch.io and kenney.nl).
# Safe to call from zsh: everything runs in bash and every URL and path is quoted.
set -euo pipefail

OUT="${1:-${XDG_CACHE_HOME:-$HOME/.cache}/tiny-earth-assets}"
UA="Mozilla/5.0 (X11; Linux x86_64) tiny-earth-fetch"
mkdir -p "${OUT}"
JAR="$(mktemp)"; trap 'rm -f "${JAR}"' EXIT

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
json_url() { python3 -I -c 'import json,sys; print(json.load(sys.stdin)["url"])'; }

# itch.io "name your own price" pack, free path ("No thanks, just take me to the downloads").
itch_url() { # user game upload_id
  local base="https://$1.itch.io/$2" tok
  tok="$(curl -sfL -A "${UA}" -c "${JAR}" -b "${JAR}" "${base}/purchase" | grep -o 'csrf_token" value="[^"]*' | head -1 | sed 's/.*value="//')"
  curl -sf -A "${UA}" -c "${JAR}" -b "${JAR}" -X POST --data-urlencode "csrf_token=${tok}" "${base}/download_url" >/dev/null
  curl -sf -A "${UA}" -c "${JAR}" -b "${JAR}" -X POST --data-urlencode "csrf_token=${tok}" "${base}/file/$3?source=game_download" | json_url
}
# kenney.nl: the page hands out a short-lived signed link.
kenney_url() { # slug download_id
  curl -sf -A "${UA}" -c "${JAR}" -b "${JAR}" "https://kenney.nl/assets/$1" -o /dev/null
  curl -sf -A "${UA}" -c "${JAR}" -b "${JAR}" -H "Referer: https://kenney.nl/assets/$1" "https://kenney.nl/download-link/$2" | json_url
}

fail=0
while IFS=$'\t' read -r kind path src want; do
  [ -z "${kind}" ] && continue
  dest="${OUT}/${path}"
  if [ -f "${dest}" ] && [ "$(sha "${dest}")" = "${want}" ]; then echo "ok (cached)  ${path}"; continue; fi
  mkdir -p "$(dirname "${dest}")"
  case "${kind}" in
    url)    url="${src}" ;;
    itch)   read -r u g id <<<"${src}"; url="$(itch_url "${u}" "${g}" "${id}")" ;;
    kenney) read -r slug id <<<"${src}"; url="$(kenney_url "${slug}" "${id}")" ;;
    *) echo "unknown kind ${kind}" >&2; exit 2 ;;
  esac
  curl -sfL -A "${UA}" -c "${JAR}" -b "${JAR}" --retry 3 -o "${dest}.part" "${url}"
  got="$(sha "${dest}.part")"
  if [ "${got}" = "${want}" ]; then mv "${dest}.part" "${dest}"; echo "ok           ${path}"
  else echo "SHA MISMATCH ${path}: got ${got}, want ${want}" >&2; mv "${dest}.part" "${dest}.mismatch"; fail=1; fi
done <<'LIST'
url	polypizza/deer.glb	https://static.poly.pizza/4b6c2a41-43c7-404c-ae37-e8c4645ff93b.glb	fabf360b22eaccccd056ee99d698a9562d15aa245821f96e4fbad6db3751604e
url	polypizza/stag.glb	https://static.poly.pizza/a9c69fbc-bf7c-4585-9a49-a82e0be1ac6b.glb	3c2df7c13a3d37c8660684e46aa1e5a2bf7e91a9b279983921d48bd93d0b67ed
url	polypizza/wolf.glb	https://static.poly.pizza/f1d12388-e39b-4157-b32a-646a1d089fc4.glb	16ac96339d06f7def9af20d5d9b27622d61e53580dab43970c9edb1bffbe8f84
url	polypizza/bone.glb	https://static.poly.pizza/dfefb65d-139f-4230-8038-9929ce237343.glb	390d953550c2cc3fabe1cecd88b8e8dd803bdaa51e2d1fe6be609fef1beb2b35
url	polypizza/raw_steak.glb	https://static.poly.pizza/128e948b-896d-4ec2-8fef-29b5e0e36302.glb	c00696352a78c3bf236caa37f431056fe495ec0a333de234c074bd14b6df46a9
url	polypizza/rope.glb	https://static.poly.pizza/79c58249-2b9e-41ca-89f5-b7ff4e7a58c5.glb	8c751143e4a65026184c20c61cad80fad75e73b3063fa50d5f07ef433147b845
url	polypizza/animal_hide.glb	https://static.poly.pizza/c6330ce3-8219-4ac2-bec1-6d14487a56b7.glb	4a48fa73736c10f6bfcbec58c5efad4f3f77c2d7428e5c99cf3d7b903ab202b0
url	opengameart/universal_animation_librarystandard.zip	https://opengameart.org/sites/default/files/universal_animation_librarystandard.zip	18ff1a7215f4852b320203e8aaf02a1578b5c8eef9027fbaedfcedc7b85a3ac2
url	opengameart/universal_animation_library_2standard.zip	https://opengameart.org/sites/default/files/universal_animation_library_2standard.zip	ec0e40d6d78fe9aaad59e322f40865a8675c22f0745e291622e54520391a9217
url	ambientcg/Grass004_1K-JPG.zip	https://ambientcg.com/get?file=Grass004_1K-JPG.zip	4b63495f459db8481f4d5144e4e9069345c81cf898cc71f2216f5dd3bb344469
url	ambientcg/Ground071_1K-JPG.zip	https://ambientcg.com/get?file=Ground071_1K-JPG.zip	1c9a5a27caeb8f71450d8bb4e10b07154787854bf7ca8165d8d2c977892c5d1f
url	ambientcg/Rock030_1K-JPG.zip	https://ambientcg.com/get?file=Rock030_1K-JPG.zip	2fd0bc2d214e2487c19062ed0798a85dd135b41cfc12bbaed42d5acae238f989
url	ambientcg/Ground080_1K-JPG.zip	https://ambientcg.com/get?file=Ground080_1K-JPG.zip	2a615944f0fe8ca943da459c362fff57f7065526f931d610b19026e49f0a7589
url	ambientcg/Snow006_1K-JPG.zip	https://ambientcg.com/get?file=Snow006_1K-JPG.zip	442ff74e547014523aaa7a4579ba6bf3e61992644e44a8cb539dd430cda1a321
url	ambientcg/Ground048_1K-JPG.zip	https://ambientcg.com/get?file=Ground048_1K-JPG.zip	3decfdd20e6c8f8c1ff02840cbd336922fca678e23987111af4bebb0a7a89c96
url	polyhaven/hdri/farm_field_puresky_2k.hdr	https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/farm_field_puresky_2k.hdr	51c732607a26aec353a418c4e2a2772257234a055be99b3716aff34a189c88d2
url	polyhaven/hdri/rogland_clear_night_1k.hdr	https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/rogland_clear_night_1k.hdr	3cc2486bdf545b1b3358ba8f2fa1ebb13211d2c6b45a376f39b8d3217ec7c028
url	polyhaven/rock_07/rock_07_1k.gltf	https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/rock_07/rock_07_1k.gltf	efcc2dcaa133ff8ad5c865dc2135772e8f5dbc83fa38db2ee2cf25382436b6e6
url	polyhaven/rock_07/rock_07.bin	https://dl.polyhaven.org/file/ph-assets/Models/gltf/8k/rock_07/rock_07.bin	e4a532a6d6cf4a08c288f501b790f32cba0528136a29959ce774c3cd39369e7e
url	polyhaven/rock_07/textures/rock_07_arm_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/rock_07/rock_07_arm_1k.jpg	1ed76e9a8542c76bdc6b7b018720ae1f52cd75d9f5ae719f613de3f5032cf4da
url	polyhaven/rock_07/textures/rock_07_diff_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/rock_07/rock_07_diff_1k.jpg	8ff1965aa1664cc4abcc0131c44ee2b97ab14d6e131d7a51429ff261eeb101c8
url	polyhaven/rock_07/textures/rock_07_nor_gl_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/rock_07/rock_07_nor_gl_1k.jpg	57cb2210951aeb376164fce5f7c65f03e5599def04873b56cad0f173c275d78d
url	polyhaven/boulder_01/boulder_01_1k.gltf	https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/boulder_01/boulder_01_1k.gltf	51487934db898b4c24072780a451e34eca5c02e3ada24a62bbc600bbc4019e92
url	polyhaven/boulder_01/textures/boulder_01_arm_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/boulder_01/boulder_01_arm_1k.jpg	c57187c5746b6be913fa53846cb44ff78743e7ca5000f131c9627b99563c2b87
url	polyhaven/boulder_01/textures/boulder_01_diff_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/boulder_01/boulder_01_diff_1k.jpg	c38f0e918f6dc16b8d386ba3cdd89805c78320c119a1ceec85856f82b09a65b8
url	polyhaven/boulder_01/boulder_01.bin	https://dl.polyhaven.org/file/ph-assets/Models/gltf/8k/boulder_01/boulder_01.bin	7f5b06503d62bd95bfe9c6b8a354a5cc8ff04a4d271a8cf87a3e3125db4232d7
url	polyhaven/boulder_01/textures/boulder_01_nor_gl_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/boulder_01/boulder_01_nor_gl_1k.jpg	0810cf6e89d89bb6eb065b4d2e2855288f5dcbd2c15c6e40ab90d462021b50aa
url	polyhaven/rock_moss_set_01/rock_moss_set_01_1k.gltf	https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/rock_moss_set_01/rock_moss_set_01_1k.gltf	c36675aca9c6b2be7785c2534cf413b03ec82a5a2a5407a2b1c0cdb0346c9727
url	polyhaven/rock_moss_set_01/textures/rock_moss_set_01_nor_gl_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/rock_moss_set_01/rock_moss_set_01_nor_gl_1k.jpg	eb4aad3f207f1dc5b624d74ae240372171626a66912bd71adf7bd3e518181d6e
url	polyhaven/rock_moss_set_01/rock_moss_set_01.bin	https://dl.polyhaven.org/file/ph-assets/Models/gltf/8k/rock_moss_set_01/rock_moss_set_01.bin	de8360e6175879aaf02c171911069cf5f1852547f9ca7f10e440085dbcc3315e
url	polyhaven/rock_moss_set_01/textures/rock_moss_set_01_rough_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/rock_moss_set_01/rock_moss_set_01_rough_1k.jpg	4d6ec46623abd8e2cdb855f59c7ce31873ad61b36b60e4de579e9e776a497c6b
url	polyhaven/rock_moss_set_01/textures/rock_moss_set_01_diff_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/rock_moss_set_01/rock_moss_set_01_diff_1k.jpg	40cea65d8aa4ee73a93b04af19963834d061eee9779c3fc2c1cba76eef812ccc
url	polyhaven/rock_moss_set_02/rock_moss_set_02_1k.gltf	https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/rock_moss_set_02/rock_moss_set_02_1k.gltf	c3b992a7622e94f7d8da97a47277a2a5177a513af0312a127ec908d4056c97db
url	polyhaven/rock_moss_set_02/textures/rock_moss_set_02_nor_gl_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/rock_moss_set_02/rock_moss_set_02_nor_gl_1k.jpg	dd2503789089fb72ef469efd14364d393e769c0de8781a251475cac7e0b6f51d
url	polyhaven/rock_moss_set_02/textures/rock_moss_set_02_diff_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/rock_moss_set_02/rock_moss_set_02_diff_1k.jpg	91dd2cc77d5198b067d77e5bdb3fa8ee7b8950aeff5aec2c1ccaddb76dcca481
url	polyhaven/rock_moss_set_02/textures/rock_moss_set_02_rough_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/rock_moss_set_02/rock_moss_set_02_rough_1k.jpg	12252219a98a560940359973e83af831abdcfab0ead3f0a2a7b135a0143105f1
url	polyhaven/rock_moss_set_02/rock_moss_set_02.bin	https://dl.polyhaven.org/file/ph-assets/Models/gltf/8k/rock_moss_set_02/rock_moss_set_02.bin	2df9d8eaaca4207529b0f613d4886d3962d0b9ffc0cdfd2bc4bf35dbcd391cb5
url	polyhaven/dry_branches_medium_01/dry_branches_medium_01_1k.gltf	https://dl.polyhaven.org/file/ph-assets/Models/gltf/1k/dry_branches_medium_01/dry_branches_medium_01_1k.gltf	23f328ded9be1e151ccd7994b303c70221551544c4857a71474c1c01a14b8a22
url	polyhaven/dry_branches_medium_01/textures/dry_branches_medium_01_arm_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/dry_branches_medium_01/dry_branches_medium_01_arm_1k.jpg	6d1ba6f4763d2815301a15bf62eaf68c345cecafb107e2681d12f26fbc657f5a
url	polyhaven/dry_branches_medium_01/textures/dry_branches_medium_01_diff_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/dry_branches_medium_01/dry_branches_medium_01_diff_1k.jpg	1fbaf810a9ca29d2faf0a179834e8dce10cf4854bafe13f63af111030b3ec660
url	polyhaven/dry_branches_medium_01/textures/dry_branches_medium_01_nor_gl_1k.jpg	https://dl.polyhaven.org/file/ph-assets/Models/jpg/1k/dry_branches_medium_01/dry_branches_medium_01_nor_gl_1k.jpg	62f5205bfec599000bb7a430e003bbada939bc8d7976a7d3ab7709fd5893413c
url	polyhaven/dry_branches_medium_01/dry_branches_medium_01.bin	https://dl.polyhaven.org/file/ph-assets/Models/gltf/8k/dry_branches_medium_01/dry_branches_medium_01.bin	969da1e8cbb2d8201e7fa0fc0dac5b19ef354b32c3d8c62dd9faa7cb3833d8ca
itch	quaternius-itch/Universal Base Characters[Standard].zip	quaternius universal-base-characters 15861669	fdbf1804c90dfc1ea03e992bff7da2dfd1a79318e13270a660180f9308455f40
itch	quaternius-itch/Stylized Nature MegaKit[Standard].zip	quaternius stylized-nature-megakit 11055123	298f6732b872e4cf7b30e6e7abf9641c7f6dc6b326df37ac089533ed7e3d58c9
itch	quaternius-itch/Textured Stylized Trees - May 2020.zip	quaternius textured-lowpoly-trees 2240237	91d0bc6d2177929124d65a81a6f4506f2c27d12f499ee9547c354e4c31d11bbe
kenney	kenney/kenney_particle-pack.zip	particle-pack 6173736574732f7061727469636c652d7061636b	b631d4b07f7002549fdcf155f01141ad482f79f3440e4e301eed49ce5f1d8958
LIST

if [ "${fail}" -ne 0 ]; then echo "Some files did not match their pinned SHA-256 (the source may have re-uploaded). See *.mismatch in ${OUT}." >&2; exit 1; fi
echo "All originals present and verified in ${OUT}"
