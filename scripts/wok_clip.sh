#!/bin/bash
# re-simulate one scored attempt exactly, check it matches, and render it:  scripts/wok_clip.sh <run> <NN> <view>
set -e
cd "$(dirname "$0")/.."; source env.sh
r=$1 n=$2 v=$3 o=logs/wok_film/$1_$2; mkdir -p logs/wok_film
s=$((70000 + 10 * 10#$n))
[ -f $o.npz ] || python -m toy_rl.wok.attempt --controller logs/wok/$r/attempts/$n/controller.py --seeds $s $((s+1)) $((s+2)) $((s+3)) --out $o.json --log ${o}_log.npz --states $o.npz
python -c "import json;a,b=(json.load(open(f)) for f in ('$o.json','logs/wok/$r/attempts/$n/result.json'));assert a['woks']==b['woks'];print('$r/$n matches the scored attempt:',a['total_outside'],'outside')"
python scripts/wok_film.py $o.npz --out ${o}_$v.mp4 --view $v "${@:4}" 2>&1 | grep -E "wrote|Traceback|Error:"
